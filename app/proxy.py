"""Reasoning-effort rewriting proxy: 客户端 -> 8091 -> llama-server(127.0.0.1:8090)

为什么要这层：Qwen4 的 chat 模板只认 low / high / xhigh / off 四种写法，
而各类客户端（Cherry Studio 的「默认/关闭/自动」等）发出的值五花八门：

  - 顶层 reasoning_effort=none   -> llama-server 静默忽略（照常思考）
  - 顶层 reasoning_effort=auto   -> Jinja 抛异常 -> HTTP 500
  - 想真关掉思考                -> 必须发 chat_template_kwargs={"enable_thinking":false,"reasoning_effort":"off"}

映射规则：
  none / off / false / 0 / enable_thinking=false -> kwargs{enable_thinking:false, reasoning_effort:off}
  auto / default / 缺省                          -> 不干预（交给服务端默认）
  minimal -> low, medium -> high, max -> xhigh
  low / high / xhigh                             -> 原样转成 kwargs
  其它未知值                                      -> 丢弃（避免 500），计数可在 /proxy/health 看
"""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

UPSTREAM = os.environ.get("PROXY_UPSTREAM", "http://127.0.0.1:8090").rstrip("/")
DATA_DIR = Path(os.environ.get("CTL_DATA", "/data"))
LOG_PATH = Path(os.environ.get("CTL_LOG_DIR", str(DATA_DIR / "logs"))) / "proxy.jsonl"
SETTINGS_PATH = DATA_DIR / "settings.json"
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_TAIL_BYTES = 262144

LOG_LOCK = threading.Lock()
CHAT_PATHS = ("/v1/chat/completions", "/v1/completions")
OFF_VALUES = {"none", "off", "false", "0", "no", "disabled"}
PASSTHROUGH = {"low", "high", "xhigh"}
ALIAS = {"minimal": "low", "medium": "high", "max": "xhigh"}
HOP_BY_HOP_REQ = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding"}
HOP_BY_HOP_RESP = {"content-length", "transfer-encoding", "connection", "content-encoding"}

STATS: dict[str, int] = {}
_LOCK = threading.Lock()
CLIENT: httpx.AsyncClient | None = None


def _make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=UPSTREAM,
        timeout=httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=10.0),
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global CLIENT
    CLIENT = _make_client()
    try:
        yield
    finally:
        if CLIENT is not None:
            await CLIENT.aclose()
            CLIENT = None


app = FastAPI(title="colab-ctl effort proxy", lifespan=lifespan)


def _get_client() -> httpx.AsyncClient:
    global CLIENT
    if CLIENT is None:
        CLIENT = _make_client()
    return CLIENT


def _bump(key: str) -> None:
    with _LOCK:
        STATS[key] = STATS.get(key, 0) + 1


def _stats_copy() -> dict[str, int]:
    with _LOCK:
        return dict(STATS)


def _load_api_token() -> str:
    if not SETTINGS_PATH.exists():
        return ""
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return str(data.get("api_token") or "")
    except Exception:
        pass
    return ""


def _require_token(request: Request) -> None:
    token = _load_api_token()
    if not token:
        return
    got = request.headers.get("x-token") or ""
    if not hmac.compare_digest(got, token):
        raise HTTPException(status_code=401, detail="invalid token")


def _log(rec: dict) -> None:
    """每请求一行 JSON：用来判断「客户端到底发没发思考开关」。"""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False)
        with LOG_LOCK:
            if LOG_PATH.exists() and LOG_PATH.stat().st_size >= LOG_MAX_BYTES:
                os.replace(LOG_PATH, LOG_PATH.with_name(LOG_PATH.name + ".1"))
            with LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:
        pass


def _read_tail_lines(path: Path, n: int, max_bytes: int = LOG_TAIL_BYTES) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        start = max(0, size - max_bytes)
        fh.seek(start)
        raw = fh.read()
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if start > 0 and lines:
        lines = lines[1:]
    return lines[-n:]


def _probe(payload: dict) -> dict:
    msgs = payload.get("messages")
    msgs = msgs if isinstance(msgs, list) else []
    return {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": payload.get("model"),
        "stream": bool(payload.get("stream")),
        "effort_raw": payload.get("reasoning_effort"),
        "enable_raw": payload.get("enable_thinking"),
        "kwargs_raw": payload.get("chat_template_kwargs"),
        "n_msgs": len(msgs),
        "hist_reasoning": sum(
            1 for m in msgs if isinstance(m, dict) and m.get("reasoning_content")
        ),
        "max_tokens": payload.get("max_tokens"),
        "t0": time.perf_counter(),
    }


def rewrite(payload: dict) -> tuple[dict, str]:
    """把请求体里的思考开关改写成模板认识的形式，返回 (body, 决策标签)。"""
    if not isinstance(payload, dict):
        return payload, "bad-body"

    kw = payload.get("chat_template_kwargs")
    kw = dict(kw) if isinstance(kw, dict) else {}

    effort = payload.pop("reasoning_effort", None)
    if effort is None:
        effort = kw.pop("reasoning_effort", None)
    else:
        kw.pop("reasoning_effort", None)

    enable = payload.pop("enable_thinking", None)
    if enable is None:
        enable = kw.pop("enable_thinking", None)
    else:
        kw.pop("enable_thinking", None)

    label = "passthrough"
    if enable is False or (isinstance(effort, str) and effort.strip().lower() in OFF_VALUES):
        kw["enable_thinking"] = False
        kw["reasoning_effort"] = "off"
        label = "off"
    elif isinstance(effort, str):
        e = effort.strip().lower()
        if e in ("", "auto", "default"):
            label = "auto"
        elif e in ALIAS:
            kw["reasoning_effort"] = ALIAS[e]
            label = f"{e}->{ALIAS[e]}"
        elif e in PASSTHROUGH:
            kw["reasoning_effort"] = e
            label = e
        else:
            label = f"drop:{e}"
    if kw:
        payload["chat_template_kwargs"] = kw
    return payload, label


def _req_headers(request: Request) -> dict[str, str]:
    return {
        k: v for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP_REQ
    }


def _resp_headers(up: httpx.Response, label: str | None) -> dict[str, str]:
    out = {
        k: v for k, v in up.headers.items()
        if k.lower() not in HOP_BY_HOP_RESP
    }
    if label:
        out["x-proxy-effort"] = label
    return out


def _finish(probe: dict | None, extra: dict) -> None:
    if not probe:
        return
    rec = {k: v for k, v in probe.items() if k != "t0"}
    rec.update(extra)
    t0 = probe.get("t0", time.perf_counter())
    rec["ms"] = round((time.perf_counter() - t0) * 1000)
    _log(rec)


def _count(payload: dict) -> dict:
    out: dict = {"reasoning_chars": 0, "content_chars": 0}
    try:
        choices = payload.get("choices")
        ch = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
        out["reasoning_chars"] = len(msg.get("reasoning_content") or "")
        out["content_chars"] = len(msg.get("content") or "")
        out["finish"] = ch.get("finish_reason")
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        out["completion_tokens"] = usage.get("completion_tokens")
    except Exception:
        pass
    return out


def _accumulate_sse_line(raw_line: bytes, acc: dict) -> None:
    line = raw_line.strip()
    if not line.startswith(b"data:"):
        return
    raw = line[5:].strip()
    if raw == b"[DONE]":
        return
    try:
        obj = json.loads(raw)
    except Exception:
        return
    if not isinstance(obj, dict):
        return
    acc["chunks"] += 1
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return
    ch = choices[0]
    if not isinstance(ch, dict):
        return
    delta = ch.get("delta")
    if isinstance(delta, dict):
        rc = delta.get("reasoning_content")
        ct = delta.get("content")
        if isinstance(rc, str):
            acc["reasoning_chars"] += len(rc)
        if isinstance(ct, str):
            acc["content_chars"] += len(ct)
    if ch.get("finish_reason"):
        acc["finish"] = ch["finish_reason"]


async def _respond(request: Request, body: bytes | None, label: str | None, probe: dict | None = None):
    client = _get_client()
    target = request.url.path
    if request.url.query:
        target += "?" + request.url.query
    req = client.build_request(
        method=request.method,
        url=target,
        content=body,
        headers=_req_headers(request),
    )
    try:
        up = await client.send(req, stream=True)
    except Exception as exc:
        _finish(probe, {"status": 502, "label": label, "err": str(exc)})
        return JSONResponse(
            {"error": {"message": f"proxy: upstream unreachable: {exc}", "type": "proxy_error"}},
            status_code=502,
        )

    ctype = up.headers.get("content-type", "application/json")
    headers = _resp_headers(up, label)

    if "text/event-stream" in ctype.lower() and up.status_code < 400:
        acc = {"reasoning_chars": 0, "content_chars": 0, "chunks": 0, "finish": None}

        async def gen():
            buf = b""
            try:
                async for chunk in up.aiter_raw():
                    if not chunk:
                        continue
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        _accumulate_sse_line(line, acc)
                    yield chunk
                if buf.strip():
                    _accumulate_sse_line(buf, acc)
            finally:
                await up.aclose()
                acc.update({"status": up.status_code, "label": label})
                _finish(probe, acc)

        return StreamingResponse(gen(), status_code=up.status_code, media_type=ctype, headers=headers)

    try:
        data = await up.aread()
    finally:
        await up.aclose()

    rec: dict = {"status": up.status_code, "label": label}
    if up.status_code >= 400:
        rec["err"] = data[:200].decode("utf-8", "replace")
    else:
        try:
            rec.update(_count(json.loads(data.decode("utf-8"))))
        except Exception:
            rec["bytes"] = len(data)
    _finish(probe, rec)
    return Response(content=data, status_code=up.status_code, media_type=ctype, headers=headers)


@app.get("/proxy/health")
async def proxy_health() -> dict:
    client = _get_client()
    try:
        r = await client.get("/health", timeout=1.5)
        up = r.json() if r.content else {}
        return {"ok": r.status_code == 200, "upstream": up, "stats": _stats_copy()}
    except Exception as exc:
        return {"ok": False, "upstream_error": str(exc), "stats": _stats_copy()}


@app.get("/proxy/log")
def proxy_log(request: Request, n: int = 30) -> dict:
    """最近 n 条请求记录，用来核对客户端发出的思考参数。"""
    _require_token(request)
    count = max(1, min(int(n), 500))
    try:
        lines = _read_tail_lines(LOG_PATH, count)
        parsed = []
        for x in lines:
            if not x.strip():
                continue
            try:
                parsed.append(json.loads(x))
            except Exception:
                continue
        return {"path": str(LOG_PATH), "lines": parsed}
    except Exception as exc:
        return {"path": str(LOG_PATH), "lines": [], "error": str(exc)}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"])
async def forward(path: str, request: Request):
    body = await request.body()
    if body and request.url.path in CHAT_PATHS:
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            payload = None
        if isinstance(payload, dict):
            probe = _probe(payload)
            payload, label = rewrite(payload)
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            _bump(label)
            return await _respond(request, body, label, probe)
    return await _respond(request, body or None, None)
