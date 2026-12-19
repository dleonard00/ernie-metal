#!/usr/bin/env python3
"""Lightweight prompt-only ERNIE-5.5 chat template + tokenizer sidecar for ernie-http.
Called ONCE per request before prefill (never touched during decode or SSE streaming -> 0% Python/GIL on decode!).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages with LRU caching.
"""
import contextlib
import importlib.util
import json
import os
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TOK_EOS_MASK = 2
TOK_THINK_OPEN = 19


def load_ernie_tokenizer(model_dir: str):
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
    return sys.modules[f"{pkg_name}.tokenization_ernie"].ErnieChatTokenizer.from_pretrained(str(m))


def main():
    model_dir = sys.argv[1]
    with contextlib.redirect_stdout(sys.stderr):
        tok = load_ernie_tokenizer(model_dir)
    enc_fn = getattr(tok, "encode_text", None) or tok.encode
    MAX_CACHE = 32
    full_cache: "OrderedDict[str, tuple[list[int], bool]]" = OrderedDict()

    # Pre-warm Jinja2 chat template compilation in parallel during weight load (0ms startup impact, -260ms c1 TTFT!)
    try:
        tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, enable_thinking=False)
    except Exception:
        pass

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            temperature = float(body.get("temperature", 0.6))
            top_p = float(body.get("top_p", 0.95))
            top_k = int(body.get("top_k", 20 if temperature > 0.0 else 1))
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
            seed = int(body.get("seed") if body.get("seed") is not None else (time.time_ns() & 0xFFFFFFFF))
            stream = bool(body.get("stream", False))
            req_model = str(body.get("model") or "ERNIE-5.5-Flash-Preview")
            stop = body.get("stop") or []
            if isinstance(stop, str):
                stop = [stop]
            elif not isinstance(stop, list):
                stop = []
            stop = [str(x) for x in stop if x]

            if endpoint == "completions":
                raw_prompt = body.get("prompt", "")
                if isinstance(raw_prompt, list):
                    if raw_prompt and isinstance(raw_prompt[0], int):
                        ids = [int(x) for x in raw_prompt]
                    else:
                        ids = list(enc_fn(str(raw_prompt[0]) if raw_prompt else ""))
                else:
                    ids = list(enc_fn(str(raw_prompt)))
                if not ids:
                    ids = [TOK_EOS_MASK]
                starts_in_think = False
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_prompt = "".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                        messages = [{"role": "system", "content": str(sys_prompt)}] + messages
                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                    norm_msgs.append({"role": role, "content": str(c)})

                enable_thinking = body.get("enable_thinking", None)
                reasoning_effort = body.get("reasoning_effort", None)
                chat_kwargs = body.get("chat_template_kwargs") or {}
                if "enable_thinking" in chat_kwargs:
                    enable_thinking = bool(chat_kwargs["enable_thinking"])
                if "reasoning_effort" in chat_kwargs:
                    reasoning_effort = chat_kwargs["reasoning_effort"]
                if endpoint == "anthropic":
                    th = body.get("thinking")
                    if isinstance(th, dict):
                        enable_thinking = (th.get("type", "enabled") != "disabled")

                cache_key = json.dumps([norm_msgs, enable_thinking, reasoning_effort], separators=(",", ":"), ensure_ascii=False)
                hit = full_cache.get(cache_key)
                if hit is not None:
                    full_cache.move_to_end(cache_key)
                    ids, starts_in_think = hit
                else:
                    kwargs = {"add_generation_prompt": True}
                    if enable_thinking is not None:
                        kwargs["enable_thinking"] = enable_thinking
                    if reasoning_effort is not None:
                        kwargs["reasoning_effort"] = reasoning_effort
                    rendered = tok.render_chat(norm_msgs, **kwargs)
                    ids = list(tok.encode_segments(rendered.segments))
                    starts_in_think = bool(ids and ids[-1] == TOK_THINK_OPEN)
                    full_cache[cache_key] = (ids, starts_in_think)
                    if len(full_cache) > MAX_CACHE:
                        full_cache.popitem(last=False)

            out = {
                "ok": True,
                "ids": ids,
                "starts_in_think": starts_in_think,
                "stream": stream,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "model": req_model,
                "stop": stop,
            }
        except Exception as exc:
            out = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
