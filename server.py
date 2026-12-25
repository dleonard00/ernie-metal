#!/usr/bin/env python3
"""Production Bare-Metal Metal 4.1 HTTP Server for ERNIE-5.5-Flash-Preview (MXFP4/FP8).

Features:
- Custom C++20/Metal 4.1 engine (libernie_metal.dylib) with ~7.6s UltraFusion cold load
- Lossless 3-layer DSpark speculative decoding (K=6 + VanillaMarkov) for c1 (T=0.0 & T>0.0!)
- Dynamic continuous-batching c2..c4 multi-slot batched decode
- Exact 128-token block Prefix Cache (aligned with HCA compress_ratio=128)
- Exact Leviathan/Chen stochastic speculative rejection sampling for T > 0
- OpenAI /v1/chat/completions (SSE & non-streaming) + Anthropic /v1/messages + /v1/models + /health
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import importlib.util
import inspect
import json
import os
import queue
import signal
import sys
import threading
import time
import types
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse


MAX_SLOTS = 8
TOK_EOS_MASK = 2
TOK_IM_END = 8
TOK_TOOL_CALL_OPEN = 17
TOK_TOOL_CALL_CLOSE = 18
TOK_THINK_OPEN = 19
TOK_THINK_CLOSE = 20
STOP_IDS = {TOK_EOS_MASK, TOK_IM_END}


def load_ernie_tokenizer(model_dir: str) -> Any:
    """Load ERNIE-5.5's official ErnieChatTokenizer cleanly as a synthetic package."""
    m = Path(model_dir)
    pkg_name = "ernie_tok_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(m)]
        sys.modules[pkg_name] = pkg
        for mod in ("encoding_ernie", "decoding_ernie", "tokenization_ernie"):
            mod_path = m / f"{mod}.py"
            spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod}", mod_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load {mod_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[f"{pkg_name}.{mod}"] = module
            spec.loader.exec_module(module)
    tok_cls = sys.modules[f"{pkg_name}.tokenization_ernie"].ErnieChatTokenizer
    return tok_cls.from_pretrained(str(m))


class ErnieMetalLib:
    def __init__(self, dylib_path: str, model_dir: str, metallib_path: str,
                 max_ctx: int = 1048576, load_dspark: bool = True):
        self.lib = ctypes.CDLL(dylib_path)

        self.lib.ernie_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32]
        self.lib.ernie_create.restype = ctypes.c_void_p

        self.lib.ernie_destroy.argtypes = [ctypes.c_void_p]
        self.lib.ernie_destroy.restype = None

        self.lib.ernie_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.ernie_slot_prefill.restype = ctypes.c_int32

        self.lib.ernie_prefill_batch_cold.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.ernie_prefill_batch_cold.restype = ctypes.c_int32

        self.lib.ernie_slot_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.ernie_slot_save_prefix.restype = None

        self.lib.ernie_slot_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.ernie_slot_release.restype = None

        self.lib.ernie_step_c1.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.ernie_step_c1.restype = ctypes.c_int32

        self.lib.ernie_step_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.ernie_step_batch.restype = ctypes.c_int32

        self.lib.ernie_get_dspark_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.ernie_get_dspark_stats.restype = None

        self.handle = self.lib.ernie_create(
            model_dir.encode("utf-8"),
            metallib_path.encode("utf-8"),
            ctypes.c_uint32(max_ctx),
            ctypes.c_int32(1 if load_dspark else 0),
        )
        if not self.handle:
            raise RuntimeError("ernie_create failed!")

    def stats(self) -> Dict[str, Any]:
        c = ctypes.c_uint64(0)
        p = ctypes.c_uint64(0)
        a = ctypes.c_uint64(0)
        e = ctypes.c_uint64(0)
        if self.handle:
            self.lib.ernie_get_dspark_stats(
                self.handle, ctypes.byref(c), ctypes.byref(p), ctypes.byref(a), ctypes.byref(e)
            )
        return {
            "cycles": c.value,
            "proposed": p.value,
            "accepted": a.value,
            "emitted": e.value,
            "mean_emit": round(e.value / c.value, 3) if c.value else 0.0,
            "accept_pct": round(100.0 * a.value / p.value, 2) if p.value else 0.0,
        }

    def close(self):
        if self.handle:
            self.lib.ernie_destroy(self.handle)
            self.handle = None


@dataclass
class ActiveReq:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    starts_in_think: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    slot: int = -1
    cached_tokens: int = 0
    gen_count: int = 0
    finished: bool = False
    finish_reason: str = "length"


class Scheduler:
    def __init__(self, engine: ErnieMetalLib, model_name: str):
        self.engine = engine
        self.model_name = model_name
        self.pending: queue.Queue[ActiveReq] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run_loop, daemon=True)
        self.worker.start()

    def submit(self, req: ActiveReq):
        self.pending.put(req)

    def stop(self):
        self.stop_event.set()
        self.worker.join(timeout=10.0)

    def _emit_token(self, req: ActiveReq, tok_id: int) -> bool:
        """Ultra-fast GPU-thread token push (ZERO tokenizer.decode on GPU thread!)."""
        if tok_id in STOP_IDS:
            req.finished = True
            req.finish_reason = "stop"
            return True
        req.gen_count += 1
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("tok", tok_id))
        if req.gen_count >= req.max_tokens:
            req.finished = True
            req.finish_reason = "length"
            return True
        return False

    def _finish_req(self, req: ActiveReq, active_map: Dict[int, ActiveReq]):
        if req.slot >= 0:
            self.engine.lib.ernie_slot_release(self.engine.handle, req.slot)
            active_map.pop(req.slot, None)
            req.slot = -1
        usage = {
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": req.gen_count,
            "total_tokens": len(req.prompt_ids) + req.gen_count,
            "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
        }
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", req.finish_reason, usage))

    def _admit_pending(self, active_map: Dict[int, ActiveReq]):
        # Drain newly arrived pending requests up to MAX_SLOTS; use TokGuard micro-coalescing
        # when idle so simultaneous c4/c8 cold bursts hit prefill_batch_cold in ONE GPU pass!
        batch: List[ActiveReq] = []
        free_cap = MAX_SLOTS - len(active_map)
        if free_cap <= 0:
            return
        while len(batch) < free_cap:
            try:
                batch.append(self.pending.get_nowait())
            except queue.Empty:
                break
        if not batch:
            return

        # Micro-burst coalescing (<= 0.8 ms idle probe, <= 2.0 ms total burst drain) ONLY when idle & short prompt!
        if not active_map and len(batch) < free_cap and len(batch[0].prompt_ids) < 256:
            deadline = time.perf_counter() + 0.0008
            while len(batch) < free_cap:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    nxt = self.pending.get(timeout=rem)
                    batch.append(nxt)
                    # Burst detected! Extend drain slightly (1.2 ms) to catch remaining c4/c8 arrivals.
                    deadline = min(deadline + 0.0012, time.perf_counter() + 0.0012)
                except queue.Empty:
                    break

        # Fast path: Multi-Slot Cold Burst Prefill when >= 2 short uncached prompts (< 256 tok, sum <= 4096) arrive together!
        if len(batch) >= 2 and all(len(r.prompt_ids) < 256 for r in batch) and sum(len(r.prompt_ids) for r in batch) <= 4096:
            nb = len(batch)
            free_slots = [s for s in range(MAX_SLOTS) if s not in active_map][:nb]
            slots_c = (ctypes.c_int32 * nb)(*free_slots)
            flat_ids: List[int] = []
            lens_list: List[int] = []
            for s, req in zip(free_slots, batch):
                req.slot = s
                active_map[s] = req
                flat_ids.extend(req.prompt_ids)
                lens_list.append(len(req.prompt_ids))
            flat_c = (ctypes.c_int32 * len(flat_ids))(*flat_ids)
            lens_c = (ctypes.c_uint32 * nb)(*lens_list)
            temps_c = (ctypes.c_float * nb)(*[r.temperature for r in batch])
            topks_c = (ctypes.c_int32 * nb)(*[r.top_k for r in batch])
            topps_c = (ctypes.c_float * nb)(*[r.top_p for r in batch])
            seeds_c = (ctypes.c_uint64 * nb)(*[r.seed for r in batch])
            firsts_c = (ctypes.c_int32 * nb)()
            rc = self.engine.lib.ernie_prefill_batch_cold(
                self.engine.handle, slots_c, flat_c, lens_c, nb,
                temps_c, topks_c, topps_c, seeds_c, firsts_c,
            )
            if rc == 0:
                for i, req in enumerate(batch):
                    req.cached_tokens = 0
                    if self._emit_token(req, int(firsts_c[i])):
                        self._finish_req(req, active_map)
                return
            # Fallback to per-slot prefill if batch call rejected
            for req in batch:
                active_map.pop(req.slot, None)
                req.slot = -1

        for req in batch:
            free_slot = next(s for s in range(MAX_SLOTS) if s not in active_map)
            req.slot = free_slot
            active_map[free_slot] = req

            arr = (ctypes.c_int32 * len(req.prompt_ids))(*req.prompt_ids)
            cached = ctypes.c_uint32(0)
            pms = ctypes.c_double(0.0)
            first_tok = ctypes.c_int32(0)
            rc = self.engine.lib.ernie_slot_prefill(
                self.engine.handle, free_slot, arr, len(req.prompt_ids),
                ctypes.c_float(req.temperature), ctypes.c_int32(req.top_k),
                ctypes.c_float(req.top_p), ctypes.c_uint64(req.seed),
                ctypes.byref(cached), ctypes.byref(pms), ctypes.byref(first_tok),
            )
            if rc != 0:
                req.finish_reason = "error"
                self._finish_req(req, active_map)
                continue
            req.cached_tokens = int(cached.value)
            done_now = self._emit_token(req, int(first_tok.value))
            # Save prefix snapshot AFTER flushing first_tok to client stream (zero TTFT impact!)
            self.engine.lib.ernie_slot_save_prefix(self.engine.handle, free_slot)
            if done_now:
                self._finish_req(req, active_map)

    def _run_loop(self):
        active_map: Dict[int, ActiveReq] = {}
        emitted_c1 = (ctypes.c_int32 * 8)()
        emitted_cnt = ctypes.c_int32(0)
        slot_arr = (ctypes.c_int32 * MAX_SLOTS)()
        emitted_batch = (ctypes.c_int32 * (MAX_SLOTS * 8))()
        cnts_batch = (ctypes.c_int32 * MAX_SLOTS)()

        while not self.stop_event.is_set():
            if not active_map:
                try:
                    first_req = self.pending.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.pending.put(first_req)

            self._admit_pending(active_map)
            if not active_map:
                continue

            if len(active_map) == 1:
                slot, req = next(iter(active_map.items()))
                rem = req.max_tokens - req.gen_count
                rc = self.engine.lib.ernie_step_c1(
                    self.engine.handle, slot, rem,
                    emitted_c1, ctypes.byref(emitted_cnt),
                )
                if rc != 0:
                    req.finish_reason = "length"
                    self._finish_req(req, active_map)
                    continue
                for i in range(int(emitted_cnt.value)):
                    if self._emit_token(req, int(emitted_c1[i])):
                        self._finish_req(req, active_map)
                        break
            else:
                slots = sorted(active_map.keys())
                B = len(slots)
                for i, s in enumerate(slots):
                    slot_arr[i] = s
                rc = self.engine.lib.ernie_step_batch(
                    self.engine.handle, slot_arr, B, emitted_batch, cnts_batch,
                )
                if rc != 0:
                    for s in list(slots):
                        req = active_map.get(s)
                        if req:
                            req.finish_reason = "length"
                            self._finish_req(req, active_map)
                    continue
                for i, s in enumerate(slots):
                    req = active_map.get(s)
                    if req is None:
                        continue
                    cnt = int(cnts_batch[i])
                    for k in range(cnt):
                        if self._emit_token(req, int(emitted_batch[i * 8 + k])):
                            self._finish_req(req, active_map)
                            break


class StreamDetokenizer:
    """UTF-8 safe incremental detokenizer + ERNIE <ernie:think>/<ernie:tool_call> splitter."""

    def __init__(self, tokenizer: Any, starts_in_think: bool):
        self.tokenizer = tokenizer
        self.in_think = starts_in_think
        self.just_closed_think = False
        self.in_tool_call = False
        self.reason_ids: List[int] = []
        self.reason_len: int = 0
        self.content_ids: List[int] = []
        self.content_len: int = 0

    def push(self, tok_id: int) -> tuple[str, str]:
        """Returns (reasoning_delta, content_delta)."""
        if tok_id == TOK_TOOL_CALL_OPEN:
            self.in_tool_call = True
            return "", ""
        if self.in_tool_call:
            if tok_id == TOK_TOOL_CALL_CLOSE:
                self.in_tool_call = False
            return "", ""
        if tok_id == TOK_THINK_OPEN:
            self.in_think = True
            return "", ""
        if tok_id == TOK_THINK_CLOSE:
            self.in_think = False
            self.just_closed_think = True
            return "", ""

        if self.in_think:
            self.reason_ids.append(tok_id)
            full = self.tokenizer.decode(self.reason_ids, skip_special_tokens=False)
            if full.endswith("\ufffd"):
                return "", ""
            delta = full[self.reason_len:]
            self.reason_len = len(full)
            return delta, ""
        else:
            self.content_ids.append(tok_id)
            full = self.tokenizer.decode(self.content_ids, skip_special_tokens=False)
            if full.endswith("\ufffd"):
                return "", ""
            if self.just_closed_think:
                stripped = full.lstrip("\n")
                if not stripped:
                    return "", ""
                self.just_closed_think = False
                self.content_len = len(full)
                return "", stripped
            delta = full[self.content_len:]
            self.content_len = len(full)
            return "", delta


def build_app(scheduler: Scheduler, tokenizer: Any, model_name: str, api_key: str = "") -> FastAPI:
    render_sig = inspect.signature(tokenizer.render_chat)
    render_params = set(render_sig.parameters.keys())

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        scheduler.stop()
        scheduler.engine.close()

    app = FastAPI(title="ERNIE-Metal Inference Server", lifespan=lifespan)

    def _check_auth(request: Request):
        if not api_key:
            return
        auth = request.headers.get("authorization", "")
        x_api = request.headers.get("x-api-key", "")
        if auth == f"Bearer {api_key}" or x_api == api_key:
            return
        raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "engine": "ernie-metal",
            "model": model_name,
            "dspark": scheduler.engine.stats(),
        }

    @app.get("/v1/models")
    async def list_models(request: Request):
        _check_auth(request)
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "ernie-metal"}],
        }

    def _prepare_prompt(messages: List[Dict[str, Any]], enable_thinking: Optional[bool] = None,
                        reasoning_effort: Optional[str] = None):
        norm_msgs = []
        for m in messages:
            role = m.get("role", "user")
            c = m.get("content", "")
            if isinstance(c, list):
                text_parts = []
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                c = "".join(text_parts)
            norm_msgs.append({"role": role, "content": c})

        kwargs: Dict[str, Any] = {"add_generation_prompt": True}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        rendered = tokenizer.render_chat(norm_msgs, **kwargs)
        ids = tokenizer.encode_segments(rendered.segments)
        starts_in_think = bool(ids and ids[-1] == TOK_THINK_OPEN)
        return ids, starts_in_think

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        _check_auth(request)
        body = await request.json()
        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 1))
        seed = int(body.get("seed") or int(time.time_ns() & 0xFFFFFFFF))
        stream = bool(body.get("stream", False))
        enable_thinking = body.get("enable_thinking", None)
        reasoning_effort = body.get("reasoning_effort", None)
        chat_kwargs = body.get("chat_template_kwargs") or {}
        if "enable_thinking" in chat_kwargs:
            enable_thinking = bool(chat_kwargs["enable_thinking"])
        if "reasoning_effort" in chat_kwargs:
            reasoning_effort = chat_kwargs["reasoning_effort"]

        prompt_ids, starts_in_think = _prepare_prompt(messages, enable_thinking, reasoning_effort)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        req = ActiveReq(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            starts_in_think=starts_in_think,
            loop=loop,
            out_q=out_q,
        )
        scheduler.submit(req)

        if not stream:
            detok = StreamDetokenizer(tokenizer, starts_in_think)
            r_parts: List[str] = []
            c_parts: List[str] = []
            finish_reason = "length"
            usage: Dict[str, Any] = {}
            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    rd, cd = detok.push(item[1])
                    if rd:
                        r_parts.append(rd)
                    if cd:
                        c_parts.append(cd)
                elif item[0] == "done":
                    finish_reason = item[1]
                    usage = item[2]
                    break
            msg: Dict[str, Any] = {"role": "assistant", "content": "".join(c_parts)}
            if r_parts:
                msg["reasoning"] = "".join(r_parts)
            return JSONResponse({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
            })

        async def event_stream():
            detok = StreamDetokenizer(tokenizer, starts_in_think)
            first_chunk = True
            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    rd, cd = detok.push(item[1])
                    if not rd and not cd:
                        continue
                    delta: Dict[str, Any] = {}
                    if first_chunk:
                        delta["role"] = "assistant"
                        first_chunk = False
                    if rd:
                        delta["reasoning"] = rd
                    if cd:
                        delta["content"] = cd
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                elif item[0] == "done":
                    finish_reason = item[1]
                    usage = item[2]
                    end_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    break

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def text_completions(request: Request):
        _check_auth(request)
        body = await request.json()
        raw_prompt = body.get("prompt", "")
        enc_fn = getattr(tokenizer, "encode_text", None) or tokenizer.encode
        if isinstance(raw_prompt, list):
            if raw_prompt and isinstance(raw_prompt[0], int):
                prompt_ids = [int(x) for x in raw_prompt]
            else:
                prompt_text = str(raw_prompt[0]) if raw_prompt else ""
                prompt_ids = list(enc_fn(prompt_text))
        else:
            prompt_ids = list(enc_fn(str(raw_prompt)))
        if not prompt_ids:
            prompt_ids = [TOK_EOS_MASK]

        max_tokens = int(body.get("max_tokens") or 256)
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 1))
        seed = int(body.get("seed") or int(time.time_ns() & 0xFFFFFFFF))
        stream = bool(body.get("stream", False))

        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        req = ActiveReq(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            starts_in_think=False,
            loop=loop,
            out_q=out_q,
        )
        scheduler.submit(req)

        if not stream:
            detok = StreamDetokenizer(tokenizer, False)
            parts: List[str] = []
            finish_reason = "length"
            usage: Dict[str, Any] = {}
            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    rd, cd = detok.push(item[1])
                    if rd:
                        parts.append(rd)
                    if cd:
                        parts.append(cd)
                elif item[0] == "done":
                    finish_reason = item[1]
                    usage = item[2]
                    break
            return JSONResponse({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "".join(parts), "logprobs": None, "finish_reason": finish_reason}],
                "usage": usage,
            })

        async def cmpl_stream():
            detok = StreamDetokenizer(tokenizer, False)
            while True:
                item = await out_q.get()
                if item[0] == "tok":
                    rd, cd = detok.push(item[1])
                    txt = rd + cd
                    if not txt:
                        continue
                    chunk = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": txt, "logprobs": None, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                elif item[0] == "done":
                    finish_reason = item[1]
                    usage = item[2]
                    end_chunk = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    break

        return StreamingResponse(cmpl_stream(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        _check_auth(request)
        body = await request.json()
        messages = list(body.get("messages") or [])
        sys_prompt = body.get("system")
        if sys_prompt:
            if isinstance(sys_prompt, list):
                sys_prompt = "".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
            messages = [{"role": "system", "content": sys_prompt}] + messages
        max_tokens = int(body.get("max_tokens") or 512)
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20 if temperature > 0 else 1))
        stream = bool(body.get("stream", False))
        seed = int(time.time_ns() & 0xFFFFFFFF)

        prompt_ids, starts_in_think = _prepare_prompt(messages, None)
        req_id = f"msg_{uuid.uuid4().hex[:16]}"
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        req = ActiveReq(
            req_id=req_id,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            starts_in_think=starts_in_think,
            loop=loop,
            out_q=out_q,
        )
        scheduler.submit(req)

        if stream:
            async def anth_stream():
                detok = StreamDetokenizer(tokenizer, starts_in_think)
                cur_block_type: Optional[str] = None
                block_idx = -1
                msg_start = {
                    "type": "message_start",
                    "message": {
                        "id": req_id, "type": "message", "role": "assistant", "model": model_name,
                        "content": [], "stop_reason": None, "stop_sequence": None,
                        "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                    },
                }
                yield f"event: message_start\ndata: {json.dumps(msg_start, ensure_ascii=False)}\n\n"
                while True:
                    item = await out_q.get()
                    if item[0] == "tok":
                        rd, cd = detok.push(item[1])
                        for btype, dkey, delta_str in (("thinking", "thinking", rd), ("text", "text", cd)):
                            if not delta_str:
                                continue
                            if cur_block_type != btype:
                                if cur_block_type is not None:
                                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                                block_idx += 1
                                cur_block_type = btype
                                init_blk = {"type": btype, dkey: ""}
                                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_idx, 'content_block': init_blk})}\n\n"
                            dtype = "thinking_delta" if btype == "thinking" else "text_delta"
                            ev = {"type": "content_block_delta", "index": block_idx, "delta": {"type": dtype, dkey: delta_str}}
                            yield f"event: content_block_delta\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    elif item[0] == "done":
                        if cur_block_type is not None:
                            yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_idx})}\n\n"
                        finish_reason = "end_turn" if item[1] == "stop" else "max_tokens"
                        usage = item[2]
                        md = {
                            "type": "message_delta",
                            "delta": {"stop_reason": finish_reason, "stop_sequence": None},
                            "usage": {"output_tokens": usage.get("completion_tokens", 0)},
                        }
                        yield f"event: message_delta\ndata: {json.dumps(md)}\n\n"
                        yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                        break
            return StreamingResponse(anth_stream(), media_type="text/event-stream")

        detok = StreamDetokenizer(tokenizer, starts_in_think)
        r_parts: List[str] = []
        c_parts: List[str] = []
        finish_reason = "end_turn"
        usage: Dict[str, Any] = {}
        while True:
            item = await out_q.get()
            if item[0] == "tok":
                rd, cd = detok.push(item[1])
                if rd:
                    r_parts.append(rd)
                if cd:
                    c_parts.append(cd)
            elif item[0] == "done":
                finish_reason = "end_turn" if item[1] == "stop" else "max_tokens"
                usage = item[2]
                break
        blocks: List[Dict[str, Any]] = []
        if r_parts:
            blocks.append({"type": "thinking", "thinking": "".join(r_parts)})
        blocks.append({"type": "text", "text": "".join(c_parts)})
        return JSONResponse({
            "id": req_id,
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": blocks,
            "stop_reason": finish_reason,
            "usage": {
                "input_tokens": usage.get("prompt_tokens", len(prompt_ids)),
                "output_tokens": usage.get("completion_tokens", 0),
                "cache_read_input_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            },
        })

    return app


def main():
    parser = argparse.ArgumentParser(description="ERNIE-Metal Bare-Metal Metal 4.1 Server")
    parser.add_argument(
        "--model-dir",
        default=os.environ.get(
            "ERNIE_MODEL_DIR",
            os.environ.get("MODEL_DIR", str(Path.home() / "models" / "baidu" / "ERNIE-5.5-Flash-Preview")),
        ),
    )
    parser.add_argument("--model-name", default="ERNIE-5.5-Flash-Preview")
    parser.add_argument("--dylib", default=str(Path(__file__).parent / "build" / "libernie_metal.dylib"))
    parser.add_argument("--metallib", default=str(Path(__file__).parent / "build" / "ernie.metallib"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8087)
    parser.add_argument("--max-ctx", type=int, default=1048576)
    parser.add_argument("--no-dspark", action="store_true")
    parser.add_argument("--api-key", default=os.environ.get("OMLX_API_KEY", os.environ.get("API_KEY", "")))
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[ernie-metal] Initializing Metal 4.1 engine + tokenizer in parallel (max_ctx={args.max_ctx}, dspark={not args.no_dspark})...", flush=True)
    tok_box: List[Any] = [None, None]
    def _load_tok():
        try:
            tok_box[0] = load_ernie_tokenizer(args.model_dir)
        except Exception as exc:
            tok_box[1] = exc
    tok_th = threading.Thread(target=_load_tok, daemon=True)
    tok_th.start()
    engine = ErnieMetalLib(args.dylib, args.model_dir, args.metallib, args.max_ctx, not args.no_dspark)
    tok_th.join()
    if tok_box[1] is not None:
        raise tok_box[1]
    tokenizer = tok_box[0]
    scheduler = Scheduler(engine, args.model_name)
    dt = time.perf_counter() - t0
    print(f"[ernie-metal] Server ready on http://{args.host}:{args.port} in {dt:.2f}s!", flush=True)

    app = build_app(scheduler, tokenizer, args.model_name, args.api_key)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
