"""Small helpers for calling GMI Cloud: key handling, chat streaming with timings, and System One decisions.

The key is read from GMI_API_KEY and never printed or saved.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "https://api.gmi-serving.com/v1"
DECISION_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"


def clean_key():
    raw = os.environ.get("GMI_API_KEY", "")
    key = "".join(c for c in raw if 33 <= ord(c) <= 126)  # drop paste artifacts such as "√" (Option+V)
    half = len(key) // 2
    if len(key) % 2 == 0 and half and key[:half] == key[half:]:  # key pasted twice
        key = key[:half]
    if not key:
        sys.exit("GMI_API_KEY is not set. Nothing was sent.")
    return key


def headers(key):
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
        "User-Agent": "overthink-brake/0.1",  # urllib's default User-Agent gets Cloudflare error 1010
    }


def stream_chat(key, body, timeout=600):
    """POST a streaming chat completion. Returns a dict with timed reasoning/content deltas, usage and timings."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers(key), method="POST")
    out = {"http_status": None, "reasoning_deltas": [], "content": "", "usage": None, "finish_reason": None,
           "error": None}
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out["http_status"] = resp.status
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if ev.get("usage"):
                    out["usage"] = ev["usage"]
                for ch in ev.get("choices", []):
                    out["finish_reason"] = ch.get("finish_reason") or out["finish_reason"]
                    d = ch.get("delta") or {}
                    now = round(time.perf_counter() - t0, 3)
                    r = d.get("reasoning_content") or d.get("reasoning")
                    if isinstance(r, str) and r:
                        out["reasoning_deltas"].append([now, r])
                    c = d.get("content")
                    if isinstance(c, str) and c:
                        out["content"] += c
                        out.setdefault("first_content_seconds", now)
    except urllib.error.HTTPError as err:
        out["http_status"] = err.code
        out["error"] = err.read().decode(errors="replace")[:2000]
    except Exception as err:  # network errors, timeouts
        out["error"] = f"{type(err).__name__}: {err}"
    out["total_seconds"] = round(time.perf_counter() - t0, 3)
    return out


def decide(key, state, questions, timeout=60):
    """POST one System One request. Returns (http_status, parsed_json_or_None, raw_text, seconds)."""
    body = {"model": DECISION_MODEL, "state": state, "questions": questions}
    req = urllib.request.Request(f"{BASE}/systemone", data=json.dumps(body).encode(), headers=headers(key),
                                 method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, raw = resp.status, resp.read().decode()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read().decode(errors="replace")
    except Exception as err:
        status, raw = None, f"{type(err).__name__}: {err}"
    secs = round(time.perf_counter() - t0, 3)
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    return status, parsed, raw, secs
