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

import json
import threading
import urllib.error
import urllib.request

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

UPSTREAM = "http://127.0.0.1:8090"
CHAT_PATHS = ("/v1/chat/completions", "/v1/completions")
OFF_VALUES = {"none", "off", "false", "0", "no", "disabled"}
PASSTHROUGH = {"low", "high", "xhigh"}
ALIAS = {"minimal": "low", "medium": "high", "max": "xhigh"}

app = FastAPI(title="colab-ctl effort proxy")
STATS: dict[str, int] = {}
_LOCK = threading.Lock()


def _bump(key: str) -> None:
    with _LOCK:
        STATS[key] = STATS.get(key, 0) + 1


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


def _headers(request: Request) -> dict:
    out = {}
    for k, v in request.headers.items():
        if k.lower() in ("host", "content-length", "connection", "accept-encoding"):
            continue
        out[k] = v
    return out


def _upstream(request: Request, body: bytes | None):
    url = UPSTREAM + request.url.path
    if request.url.query:
        url += "?" + request.url.query
    req = urllib.request.Request(url, data=body, method=request.method,
                                 headers=_headers(request))
    return urllib.request.urlopen(req, timeout=900)


def _respond(request: Request, body: bytes | None, label: str | None):
    try:
        up = _upstream(request, body)
    except urllib.error.HTTPError as exc:
        data = exc.read()
        resp = Response(content=data, status_code=exc.code,
                        media_type=exc.headers.get("Content-Type", "application/json"))
        if label:
            resp.headers["x-proxy-effort"] = label
        return resp
    except Exception as exc:
        return JSONResponse(
            {"error": {"message": f"proxy: upstream unreachable: {exc}", "type": "proxy_error"}},
            status_code=502)

    ctype = up.headers.get("Content-Type", "application/json")
    extra = {"x-proxy-effort": label} if label else {}
    if "text/event-stream" in ctype:
        def gen():
            try:
                while True:
                    chunk = up.read(512)
                    if not chunk:
                        break
                    yield chunk
            finally:
                up.close()

        return StreamingResponse(gen(), media_type=ctype, headers=extra)

    data = up.read()
    up.close()
    return Response(content=data, status_code=up.status, media_type=ctype, headers=extra)


@app.get("/proxy/health")
def proxy_health() -> dict:
    try:
        with urllib.request.urlopen(UPSTREAM + "/health", timeout=5) as r:
            up = json.loads(r.read().decode() or "{}")
        return {"ok": True, "upstream": up, "stats": dict(STATS)}
    except Exception as exc:
        return {"ok": False, "upstream": str(exc), "stats": dict(STATS)}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD"])
async def forward(path: str, request: Request):
    body = await request.body()
    if body and request.url.path in CHAT_PATHS:
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            payload = None
        if isinstance(payload, dict):
            payload, label = rewrite(payload)
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            _bump(label)
            return _respond(request, body, label)
    return _respond(request, body or None, None)
