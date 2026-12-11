"""colab-ctl — 本机 Colab GPU 会话控制台。

把「创建 Colab 会话 → 建 SSH 隧道 → 远程拉起 llama-server → 空闲自动停」这套
手工流程做成一个带网页的面板。面板本身不占 GPU，不烧 CU。
"""
from __future__ import annotations

import hmac
import json
import os
import re
import signal
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------- paths

DATA = Path(os.environ.get("CTL_DATA", "/data"))
LOGS = DATA / "logs"
TMP = DATA / "tmp"
HOME = DATA / "home"
for _d in (DATA, LOGS, TMP, HOME, DATA / "config"):
    _d.mkdir(parents=True, exist_ok=True)

SETTINGS_PATH = DATA / "settings.json"
RUNTIME_MODE_PATH = DATA / "runtime_mode.json"
DB_PATH = DATA / "usage.db"
PROXY_URL = os.environ.get("PROXY_URL", "http://127.0.0.1:8091").rstrip("/")
LOG_MAX_BYTES = 2 * 1024 * 1024
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")

DEFAULTS = {
    "preset": "l4-qwen4",
    "idle_minutes": 15,
    "auto_stop": True,
    "api_token": "",
    "llama_api_key": "qwen4-local-2026",
    "model_alias": "qwen4-abl",
    "reasoning": "high",  # off | auto | low | medium | high | xhigh
    "session_name": "ctl",
    "port": 8090,
}

PRESETS = {
    "l4-qwen4": {
        "label": "L4 · Qwen4-35B (UD-Q3_K_XL · 192K)",
        "model_short": "Qwen4-35B",
        "desc": "省 CU 极速 · 全进显存 192K",
        "gpu": "L4",
        "quant": "UD-Q3_K_XL",
        "ctx": 196608,
        "np": 1,
        "ple_cpu": True,
        "ot_rules": ["per_layer_token_embd=CPU"],
        "kv_type": "q8_0",
        "reasoning_mode": "qwen4",
        "size_gb": 31,
        "vram_hint": "~21 GB",
        "speed_hint": "~40 tok/s",
        "repo_base": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q3_K_XL",
        "shards": [
            ("Qwen4-35B-A3B-abliterated-UD-Q3_K_XL-00001-of-00002.gguf", 19360743520),
            ("Qwen4-35B-A3B-abliterated-UD-Q3_K_XL-00002-of-00002.gguf", 11520258240),
        ],
    },
    "l4-qwen4-q4xl": {
        "label": "L4 · Qwen4-35B (UD-Q4_K_XL · 256K)",
        "model_short": "Qwen4-35B Q4XL",
        "desc": "省 CU 高精 · 逼近 Q8 · 256K",
        "gpu": "L4",
        "quant": "UD-Q4_K_XL",
        "ctx": 262144,
        "np": 1,
        "ple_cpu": True,
        "ot_rules": ["per_layer_token_embd=CPU", r"blk\.(2[89]|3[0-9]|40)\.ffn_.*_exps=CPU"],
        "kv_type": "q8_0",
        "reasoning_mode": "qwen4",
        "size_gb": 36,
        "vram_hint": "~21 GB",
        "speed_hint": "~28 tok/s",
        "repo_base": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q4_K_XL",
        "shards": [
            ("Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144),
            ("Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240),
        ],
    },
    "g4-qwen38": {
        "label": "G4 · Qwen3.8-180B (i1-IQ4_XS · 256K)",
        "model_short": "Qwen3.8-180B",
        "desc": "超长文与超长翻译主力 · 256K",
        "gpu": "G4",
        "quant": "i1-IQ4_XS",
        "ctx": 262144,
        "np": 1,
        "ple_cpu": True,
        "ot_rules": ["per_layer_token_embd=CPU"],
        "kv_type": "q8_0",
        "reasoning_mode": "qwen38",
        "size_gb": 97,
        "vram_hint": "~70 GB",
        "speed_hint": "~75 tok/s",
        "repo_base": "https://huggingface.co/mradermacher/Qwen3.8-Flash-Next-Uncensored-i1-GGUF/resolve/main",
        "shards": [
            ("Qwen3.8-Flash-Next-Uncensored.i1-IQ4_XS.gguf", 97473155360),
        ],
    },
    "g4-glm45": {
        "label": "G4 · GLM-4.5-Air (Q4_K_M · 128K)",
        "model_short": "GLM-4.5-Air",
        "desc": "去 AI 味 Unslop · 中长篇写作",
        "gpu": "G4",
        "quant": "Q4_K_M",
        "ctx": 131072,
        "np": 1,
        "ple_cpu": False,
        "ot_rules": [],
        "kv_type": "q8_0",
        "reasoning_mode": "toggle",
        "size_gb": 74,
        "vram_hint": "~84 GB",
        "speed_hint": "~65 tok/s",
        "repo_base": "https://huggingface.co/mr-andrey-isachenko/Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-GGUF/resolve/main",
        "shards": [
            ("Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-Q4_K_M-00001-of-00002.gguf", 44674498720),
            ("Tenet-GLM-4.5-Air-106B-A12B-Abliterated-Unslop-v3-Q4_K_M-00002-of-00002.gguf", 29770534048),
        ],
    },
}

LEGACY_PRESET_MAP = {
    "l4-q2": "l4-qwen4",
    "l4-glm47": "l4-qwen4-q4xl",
    "g4-q8": "g4-qwen38",
}

LLAMA_REL = "https://github.com/ggml-org/llama.cpp/releases/download/b12977"

# ---------------------------------------------------------------- state

LOCK = threading.RLock()
LOG_LOCK = threading.Lock()
CLI_LOCK = threading.Lock()

STATE: dict = {
    "state": "stopped",       # stopped | starting | running | stopping | error
    "step": "",
    "error": "",
    "session": "",
    "preset": "",
    "since": 0.0,
    "health": False,
    "last_activity": 0.0,
    "balance": None,
    "rate": None,
    "active_assignments": 0,
    "stop_reason": "",
    "boot_tail": "",
}

TUNNEL_PROC: subprocess.Popen | None = None
BOOT_PROC: subprocess.Popen | None = None
BOOT_RETRY: dict = {"done": False, "n": 0}
BOOT_LOG_OFFSET: int = 0
TUNNEL_RETRY: dict = {"next": 0.0, "delay": 20}
TUNNEL_FAILS: dict = {"n": 0}


def now() -> float:
    return time.time()


def load_settings() -> dict:
    s = dict(DEFAULTS)
    if SETTINGS_PATH.exists():
        try:
            raw = json.loads(SETTINGS_PATH.read_text("utf-8"))
            if isinstance(raw, dict):
                s.update(raw)
        except Exception:
            pass
    if s.get("preset") not in PRESETS:
        s["preset"] = LEGACY_PRESET_MAP.get(s.get("preset"), DEFAULTS["preset"])
    return s


def save_settings(patch: dict) -> dict:
    s = load_settings()
    for k, v in patch.items():
        if k in DEFAULTS:
            s[k] = v
    SETTINGS_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), "utf-8")
    return s


def _write_runtime_mode(preset_key: str) -> None:
    """Persist the active session's reasoning protocol so 8091 proxy matches running server."""
    preset = PRESETS.get(preset_key)
    if not preset:
        return
    try:
        RUNTIME_MODE_PATH.write_text(
            json.dumps({"preset": preset_key, "reasoning_mode": preset["reasoning_mode"]}, ensure_ascii=False),
            "utf-8",
        )
    except Exception:
        pass


def _clear_runtime_mode() -> None:
    try:
        if RUNTIME_MODE_PATH.exists():
            RUNTIME_MODE_PATH.unlink()
    except Exception:
        pass


def get_state_snapshot() -> dict:
    with LOCK:
        return dict(STATE)


def set_state(**kw) -> None:
    with LOCK:
        STATE.update(kw)


def _rotate_if_needed(path: Path, max_bytes: int = LOG_MAX_BYTES) -> None:
    if path.exists() and path.stat().st_size >= max_bytes:
        os.replace(path, path.with_name(path.name + ".1"))


def log_to(name: str, msg: str) -> None:
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}\n"
    path = LOGS / f"{name}.log"
    with LOG_LOCK:
        _rotate_if_needed(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def _read_tail_lines(path: Path, max_lines: int, max_bytes: int = 262144) -> list[str]:
    if not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        start = max(0, size - max_bytes)
        f.seek(start)
        raw = f.read()
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if start > 0 and lines:
        lines = lines[1:]
    return lines[-max_lines:]


def _session_in_status(session: str, out: str) -> bool:
    return bool(re.search(rf"(?<![\w-]){re.escape(session)}(?![\w-])", out))


# ---------------------------------------------------------------- colab cli

def cli_env() -> dict:
    env = dict(os.environ)
    env["HOME"] = str(HOME)
    env["XDG_CONFIG_HOME"] = str(DATA / "config")
    env["XDG_DATA_HOME"] = str(HOME / ".local" / "share")
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    env["PATH"] = "/usr/local/bin:/usr/bin:/bin:" + env.get("PATH", "")
    return env


NEED_LOGIN_MARKERS = ("accounts.google.com", "authorization code", "Aborted.")


def run_cli(args: list[str], timeout: int = 120) -> tuple[int, str]:
    # 串行化：并发调用会同时刷新 OAuth token，触发重新登录
    with CLI_LOCK:
        try:
            p = subprocess.run(["colab", *args], capture_output=True, text=True,
                               timeout=timeout, env=cli_env(), stdin=subprocess.DEVNULL)
            out = (p.stdout or "") + (p.stderr or "")
            return p.returncode, out.strip()
        except subprocess.TimeoutExpired:
            return 124, f"timeout after {timeout}s: colab {' '.join(args)}"
        except FileNotFoundError:
            return 127, "colab CLI 未安装"


def needs_login(out: str) -> bool:
    return any(m in out for m in NEED_LOGIN_MARKERS)


def parse_usage() -> dict:
    rc, out = run_cli(["usage"], 90)
    r: dict = {"balance": None, "rate": None, "assignments": 0}
    m = re.search(r"Current balance:\s*([\d.]+)", out)
    if m:
        r["balance"] = float(m.group(1))
    m = re.search(r"Usage rate:\s*([\d.]+)", out)
    if m:
        r["rate"] = float(m.group(1))
    m = re.search(r"Active assignments:\s*(\d+)", out)
    if m:
        r["assignments"] = int(m.group(1))
    if rc != 0 and r["balance"] is None:
        r["error"] = out[-300:]
    return r


# ---------------------------------------------------------------- tunnel

def tunnel_alive() -> bool:
    with LOCK:
        p = TUNNEL_PROC
    return bool(p and p.poll() is None)


def start_tunnel(session: str, port: int) -> bool:
    global TUNNEL_PROC
    if not SESSION_RE.match(session):
        log_to("panel", f"tunnel skipped: invalid session name {session!r}")
        return False
    # 关键防护：colab ssh -s NAME 在会话不存在时会「顺手建一个 CPU 会话」，
    # 那样会白烧 CU。所以先确认会话真的在，再起隧道。
    rc, out = run_cli(["status"], 90)
    if not _session_in_status(session, out):
        log_to("panel", f"tunnel skipped: session '{session}' not active")
        return False
    kill_tunnel()
    proxy = f"colab ssh --proxy-mode -s {session}"
    cmd = [
        "ssh", "-N", "-g", "-L", f"{port}:localhost:{port}",
        "-i", str(HOME / ".ssh" / "id_ed25519"),
        "-o", "IdentitiesOnly=yes",
        "-o", f"ProxyCommand={proxy}",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "ConnectTimeout=20",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        "root@colab-runtime",
    ]
    tlog = LOGS / "tunnel.log"
    with LOG_LOCK:
        _rotate_if_needed(tlog)
    try:
        with open(tlog, "ab", buffering=0) as logf:
            logf.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} start tunnel {session}\n".encode())
            proc = subprocess.Popen(cmd, env=cli_env(), stdout=logf,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        with LOCK:
            TUNNEL_PROC = proc
    except Exception as e:  # pragma: no cover
        log_to("panel", f"tunnel spawn failed: {e}")
        return False
    time.sleep(3)
    ok = tunnel_alive()
    log_to("panel", f"tunnel started ok={ok} pid={proc.pid}")
    return ok


def kill_tunnel() -> None:
    global TUNNEL_PROC
    with LOCK:
        p, TUNNEL_PROC = TUNNEL_PROC, None
    if not p or p.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception:
        try:
            p.terminate()
        except Exception:
            pass
    try:
        p.wait(timeout=10)
    except Exception:
        pass
    log_to("panel", "tunnel stopped")


# ---------------------------------------------------------------- bootstrap

def bootstrap_src(preset: dict, s: dict) -> str:
    shards = ", ".join(f'({name!r}, {size})' for name, size in preset["shards"])
    return f'''import os, subprocess, sys, time, urllib.request
MODEL_SHORT = {preset["model_short"]!r}
QUANT = {preset["quant"]!r}
CTX = {preset["ctx"]}
NP = {preset["np"]}
OT_RULES = {preset.get("ot_rules", [])!r}
KV_TYPE = {preset.get("kv_type", "q8_0")!r}
REASONING_MODE = {preset.get("reasoning_mode", "qwen4")!r}
APIKEY = {s["llama_api_key"]!r}
ALIAS = {s.get("model_alias", "qwen4-abl")!r}
REASONING = {s.get("reasoning", "high")!r}
# off   -> --reasoning off
# auto  -> 不传服务端开关，由客户端/代理控制
# low/medium/high/xhigh -> qwen4(low/high/xhigh), qwen38(low/medium/xhigh), toggle(--reasoning on)
if REASONING == "off":
    REASON_ARGS = ["--reasoning", "off"]
elif REASONING in ("low", "medium", "high", "xhigh"):
    if REASONING_MODE == "qwen4":
        _eff = "high" if REASONING == "medium" else REASONING
        REASON_ARGS = ["--reasoning", "on", "--reasoning-effort", _eff]
    elif REASONING_MODE == "qwen38":
        _eff = "xhigh" if REASONING == "high" else REASONING
        REASON_ARGS = ["--reasoning", "on", "--reasoning-effort", _eff]
    else:
        REASON_ARGS = ["--reasoning", "on"]
else:
    REASON_ARGS = []
PORT = {s["port"]}
SHARDS = [{shards}]
REPO_BASE = {preset["repo_base"]!r}
REL = {LLAMA_REL!r}
ROOT = "/content"
LL = ROOT + "/llama128"
LLDIR = LL + "/llama-b12977"
MODELS = ROOT + "/models"

def say(*a):
    print("[boot]", *a, flush=True)

def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True)

def dl(url, out, size=None):
    if os.path.exists(out) and (size is None or os.path.getsize(out) == size):
        say("skip", os.path.basename(out)); return True
    say("download", os.path.basename(out))
    sh('curl -L --fail --retry 3 --retry-delay 5 -sS -o "%s" "%s"' % (out, url))
    got = os.path.getsize(out) if os.path.exists(out) else 0
    ok = (got > 0) if size is None else (got == size)
    say("size", got, "expected", size, "ok", ok)
    return ok

os.makedirs(LL, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

if not os.path.exists(LLDIR + "/llama-server"):
    say("fetch llama.cpp runtime")
    if not dl(REL + "/llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", LL + "/llama.tgz"):
        say("ERROR: download failed: llama.tgz"); sys.exit(1)
    if not dl(REL + "/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", LL + "/cudart.tgz"):
        say("ERROR: download failed: cudart.tgz"); sys.exit(1)
    sh('tar -xzf "%s/llama.tgz" -C "%s"' % (LL, LL))
    sh('tar -xzf "%s/cudart.tgz" -C "%s"' % (LL, LL))
    sh('chmod +x "%s"/llama-server' % LLDIR)

# 每次启动都补 cudart：幂等、只有几百 MB，能防「目录名变了/上次没拷全」导致的 CPU 退化
if not os.path.exists(LLDIR + "/libcudart.so.12"):
    say("fix cudart into", LLDIR)
    sh('cp "%s"/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64/lib/*.so* "%s"/ 2>/dev/null' % (LL, LLDIR))
    sh('find "%s" -name "libcudart.so*" -exec cp -a -t "%s" {{}} + 2>/dev/null' % (LL, LLDIR))
    sh('find "%s" -name "libcublas*.so*" -exec cp -a -t "%s" {{}} + 2>/dev/null' % (LL, LLDIR))

say("runtime present:", os.path.exists(LLDIR + "/llama-server"))
say("gpu:", sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").stdout.strip())
say("cudart:", sh('ls "%s"/libcudart.so* 2>/dev/null | head -3' % LLDIR).stdout.strip() or "MISSING")
dev = sh('LD_LIBRARY_PATH="%s:/usr/lib64-nvidia" "%s/llama-server" --list-devices' % (LLDIR, LLDIR))
say("devices:", " ".join(dev.stdout.split())[:200])
if "CUDA0" not in dev.stdout:
    # 不在这里硬失败：有时只是 cudart 少拷了一个，日志留下来给面板显示
    say("ERROR: llama.cpp 看不到 CUDA 设备（会退化成 CPU，解码只有 ~7 t/s）")

keep_files = {{name for name, _ in SHARDS}}
for fn in os.listdir(MODELS):
    if fn.endswith(".gguf") and fn not in keep_files:
        try:
            os.remove(os.path.join(MODELS, fn))
            say("cleanup old model:", fn)
        except Exception:
            pass

for name, size in SHARDS:
    if not dl(REPO_BASE + "/" + name, MODELS + "/" + name, size):
        say("ERROR: download failed:", name)
        sys.exit(1)

sh("pkill -f llama-server")
time.sleep(2)

cmd = [LLDIR + "/llama-server", "-m", MODELS + "/" + SHARDS[0][0],
       "-ngl", "99", "-fit", "off", "-fa", "on",
       "-c", str(CTX), "-np", str(NP), "--jinja", "--alias", ALIAS,
       "--api-key", APIKEY,
       *REASON_ARGS,
       "--temp", "0.85", "--top-p", "0.92", "--top-k", "60",
       "--min-p", "0.05", "--repeat-penalty", "1.10", "--presence-penalty", "0.2",
       "--host", "127.0.0.1", "--port", str(PORT)]
if KV_TYPE:
    cmd += ["-ctk", KV_TYPE, "-ctv", KV_TYPE]
for _rule in OT_RULES:
    cmd += ["-ot", _rule]

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LLDIR + ":/usr/lib64-nvidia"
lf = open("/content/server.log", "w")
subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
lf.close()

ok = False
for i in range(240):
    time.sleep(3)
    if i % 5 == 0:
        say("waiting", i * 3, "s")
    try:
        if urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3).status == 200:
            say("SERVER UP after", i * 3, "s"); ok = True; break
    except Exception:
        pass
if not ok:
    say("FAILED, server.log tail:")
    try:
        print(open("/content/server.log").read()[-3000:])
    except Exception:
        pass
else:
    say("ready:", MODEL_SHORT, QUANT, "ctx", CTX, "np", NP, "kv", KV_TYPE or "f16")
'''


def start_bootstrap(session: str, preset_key: str, s: dict) -> None:
    global BOOT_PROC, BOOT_LOG_OFFSET
    kill_bootstrap()
    src = bootstrap_src(PRESETS[preset_key], s)
    path = TMP / f"bootstrap_{preset_key}.py"
    path.write_text(src, "utf-8")
    blog = LOGS / "bootstrap.log"
    with LOG_LOCK:
        _rotate_if_needed(blog)
        offset = blog.stat().st_size if blog.exists() else 0
        with open(blog, "ab", buffering=0) as logf:
            logf.write(
                f"\n=== {datetime.now().isoformat(timespec='seconds')} bootstrap {preset_key} session={session}\n".encode()
            )
            proc = subprocess.Popen(
                ["colab", "exec", "-s", session, "-f", str(path), "--timeout", "0"],
                env=cli_env(), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
            )
    with LOCK:
        BOOT_PROC = proc
        BOOT_LOG_OFFSET = offset
    log_to("panel", f"bootstrap spawned pid={proc.pid} session={session}")


def kill_bootstrap() -> None:
    global BOOT_PROC
    with LOCK:
        p, BOOT_PROC = BOOT_PROC, None
    if p and p.poll() is not None:
        return
    if p:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            try:
                p.terminate()
            except Exception:
                pass


def _read_current_boot_text() -> str:
    f = LOGS / "bootstrap.log"
    if not f.exists():
        return ""
    with LOCK:
        offset = BOOT_LOG_OFFSET
    try:
        size = f.stat().st_size
        start = offset if size >= offset else 0
        with open(f, "rb") as fh:
            fh.seek(start)
            return fh.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def boot_died_kernel() -> bool:
    """引导进程退出且日志显示是内核连接丢失（不是普通报错）→ 值得重跑一次。"""
    with LOCK:
        p = BOOT_PROC
    if p is None or p.poll() is None:
        return False
    tail = _read_current_boot_text()[-6000:]
    if not tail:
        return False
    return ("Connection was lost" in tail) or ("Kernel died" in tail)


def boot_tail(n: int = 6) -> str:
    text = _read_current_boot_text()
    if not text:
        return ""
    lines = text.splitlines()
    keep = [x for x in lines[-80:] if x.startswith("[boot]") or x.startswith("===")]
    return " | ".join(keep[-n:])


# ---------------------------------------------------------------- probes

def probe_health(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def probe_activity(port: int, api_key: str) -> bool:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/slots",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read().decode())
        return any(bool(slot.get("is_processing")) for slot in data)
    except Exception:
        return False


# ---------------------------------------------------------------- usage db

def db() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.execute("CREATE TABLE IF NOT EXISTS samples (ts REAL, balance REAL, rate REAL, state TEXT)")
    return c


def record_usage() -> None:
    u = parse_usage()
    with LOCK:
        if u["balance"] is not None:
            STATE["balance"] = u["balance"]
        if u["rate"] is not None:
            STATE["rate"] = u["rate"]
        STATE["active_assignments"] = u["assignments"]
        st_name = STATE["state"]
    try:
        c = db()
        c.execute("INSERT INTO samples VALUES (?,?,?,?)",
                  (now(), u["balance"], u["rate"], st_name))
        c.commit()
        c.close()
    except Exception as e:
        log_to("panel", f"usage db error: {e}")


# ---------------------------------------------------------------- orchestrate

def sync_pubkey(session: str) -> None:
    """把本容器的公钥写进远端 /root/.ssh/authorized_keys。

    为什么需要：VM 创建时授权的是「创建那一刻」容器的公钥。如果之后面板容器被重建、
    或用别的 key 覆盖过 ~/.ssh，隧道就会一直 `Permission denied (publickey)`，
    表现为每 5 秒重连一次、日志刷屏。先对齐公钥，再连隧道。
    """
    pubfile = HOME / ".ssh" / "id_ed25519.pub"
    if not pubfile.exists():
        log_to("panel", "pubkey missing, skip sync")
        return
    pub = pubfile.read_text("utf-8").strip()
    tmpdir = DATA / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    script = tmpdir / "sync_key.py"
    script.write_text(
        "import os\n"
        f"k = {pub!r}\n"
        "p = '/root/.ssh/authorized_keys'\n"
        "os.makedirs('/root/.ssh', exist_ok=True)\n"
        "old = open(p).read() if os.path.exists(p) else ''\n"
        "if k not in old:\n"
        "    with open(p, 'a') as f:\n"
        "        if old and not old.endswith(chr(10)):\n"
        "            f.write(chr(10))\n"
        "        f.write(k + chr(10))\n"
        "os.chmod(p, 0o600)\n"
        "print('authorized_keys synced')\n",
        "utf-8",
    )
    rc, out = run_cli(["exec", "-s", session, "-f", str(script), "--timeout", "120"], 240)
    log_to("panel", f"pubkey sync rc={rc}: {out[-160:]}")


def do_start() -> None:
    s = load_settings()
    key = s["preset"] if s["preset"] in PRESETS else DEFAULTS["preset"]
    preset = PRESETS[key]
    session = s["session_name"]
    _write_runtime_mode(key)
    try:
        set_state(state="starting", step="创建 Colab 会话", error="", session=session,
                  preset=key, since=now(), stop_reason="", health=False,
                  last_activity=now(), boot_tail="")
        with LOCK:
            BOOT_RETRY.update(done=False, n=0)
            TUNNEL_RETRY.update(next=0.0, delay=20)
            TUNNEL_FAILS["n"] = 0
        log_to("panel", f"start preset={key} gpu={preset['gpu']} session={session}")

        rc, out = run_cli(["new", "-s", session, "--gpu", preset["gpu"]], 600)
        log_to("panel", f"new rc={rc}: {out[-300:]}")
        if needs_login(out):
            raise RuntimeError("需要重新登录 Colab：OAuth token 失效")
        if rc != 0:
            low = out.lower()
            if "503" in out or "capacity" in low:
                time.sleep(25)
                set_state(step="容量不足，重试创建会话")
                rc, out = run_cli(["new", "-s", session, "--gpu", preset["gpu"]], 600)
                log_to("panel", f"new retry rc={rc}: {out[-300:]}")
        if rc != 0:
            raise RuntimeError(out[-400:] or "colab new failed")

        set_state(step="同步 SSH 公钥")
        try:
            sync_pubkey(session)
        except Exception as e:  # 非致命
            log_to("panel", f"pubkey sync failed: {e}")

        set_state(step="建立 SSH 隧道")
        if not start_tunnel(session, s["port"]):
            time.sleep(8)
            if not start_tunnel(session, s["port"]):
                raise RuntimeError("隧道建立失败（可查看 tunnel.log）")

        set_state(step="远程下载运行时与模型（首次约 5–10 分钟）")
        start_bootstrap(session, key, s)

        set_state(state="running", step="等待模型就绪", health=False, last_activity=now())
        log_to("panel", "session running")
    except Exception as e:
        log_to("panel", f"start failed: {e}")
        set_state(state="error", step="启动失败", error=str(e))


def do_stop(reason: str = "manual") -> None:
    s = load_settings()
    with LOCK:
        session = STATE.get("session") or s["session_name"]
        STATE.update(state="stopping", step="关闭隧道", stop_reason=reason)
    log_to("panel", f"stop reason={reason} session={session}")
    kill_bootstrap()
    kill_tunnel()
    set_state(step="终止 Colab 会话")
    rc, out = run_cli(["stop", "-s", session], 300)
    log_to("panel", f"stop rc={rc}: {out[-200:]}")
    _clear_runtime_mode()
    set_state(state="stopped", step="", health=False, since=now())
    record_usage()


def tick() -> None:
    snap = get_state_snapshot()
    if snap["state"] != "running":
        return
    s = load_settings()
    port = s["port"]
    session = snap.get("session") or s["session_name"]
    preset_key = snap.get("preset") or s["preset"]
    if preset_key not in PRESETS:
        preset_key = DEFAULTS["preset"]

    health = probe_health(port)
    active = probe_activity(port, s["llama_api_key"]) if health else False
    tail_str = "" if health else boot_tail()

    was_healthy = snap["health"]
    should_idle_stop = False
    should_retry_boot = False
    with LOCK:
        if STATE["state"] != "running":
            return
        STATE["health"] = health
        if health:
            if not was_healthy:
                STATE["last_activity"] = now()
                STATE["step"] = ""
            elif active:
                STATE["last_activity"] = now()
            idle = now() - STATE["last_activity"]
            if s["auto_stop"] and idle > s["idle_minutes"] * 60:
                should_idle_stop = True
                idle_sec = int(idle)
        else:
            if tail_str:
                STATE["boot_tail"] = tail_str
            if not BOOT_RETRY["done"] and boot_died_kernel():
                BOOT_RETRY.update(done=True, n=BOOT_RETRY["n"] + 1)
                should_retry_boot = True

    if should_idle_stop:
        log_to("panel", f"idle {idle_sec}s > {s['idle_minutes']}min, auto stop")
        do_stop(reason="idle")
        return

    if should_retry_boot:
        # Colab 内核偶发 "Connection was lost."：/content 还在，重跑只补隧道后那段，几乎不下载
        log_to("panel", "bootstrap died with 'Connection was lost', retrying once")
        set_state(step="内核掉线，自动重跑引导（复用已下载文件）")
        try:
            start_bootstrap(session, preset_key, s)
        except Exception as e:
            log_to("panel", f"bootstrap retry failed: {e}")

    if not tunnel_alive():
        with LOCK:
            if STATE["state"] != "running" or now() < TUNNEL_RETRY["next"]:
                return
            delay = TUNNEL_RETRY["delay"]
        log_to("panel", f"tunnel died, restarting (delay={delay}s)")
        set_state(step="隧道断开，重连中")
        try:
            sync_pubkey(session)
        except Exception as e:
            log_to("panel", f"pubkey resync failed: {e}")
        ok = start_tunnel(session, port)
        with LOCK:
            if STATE["state"] != "running":
                return
            if ok:
                TUNNEL_RETRY.update(next=0.0, delay=20)
                TUNNEL_FAILS["n"] = 0
                STATE["step"] = "模型运行中" if STATE["health"] else "等待模型就绪"
            else:
                TUNNEL_FAILS["n"] += 1
                TUNNEL_RETRY.update(
                    next=now() + TUNNEL_RETRY["delay"],
                    delay=min(180, TUNNEL_RETRY["delay"] * 2),
                )
                if TUNNEL_FAILS["n"] >= 4:
                    STATE.update(
                        state="error",
                        step="隧道重连失败",
                        error="连续多次重连失败：先在面板点「停止」，再点「启动」。"
                              "如果是刚换过会话，这是 host key 变更导致的，重启面板容器即可。",
                    )


def supervisor() -> None:
    last_usage = 0.0
    while True:
        try:
            tick()
        except Exception as e:
            log_to("panel", f"tick error: {e}")
        if now() - last_usage > 240:
            last_usage = now()
            try:
                record_usage()
            except Exception as e:
                log_to("panel", f"usage error: {e}")
        time.sleep(10)


def reconcile() -> None:
    s = load_settings()
    rc, out = run_cli(["status"], 120)
    log_to("panel", f"reconcile rc={rc}: {out[-200:]}")
    if needs_login(out):
        with LOCK:
            if STATE["state"] == "stopped":
                STATE.update(
                    state="error",
                    step="需要登录 Colab",
                    error="OAuth token 不可用：在 NAS 上跑 colab 登录后，把 "
                          "~/.local/share/python_keyring/keyring_pass.cfg 覆盖到 "
                          "/volume1/docker/colab-ctl/secrets/ 再重启容器",
                )
        return
    session = s["session_name"]
    if rc == 0 and "no active sessions" not in out.lower() and _session_in_status(session, out):
        _write_runtime_mode(s["preset"])
        with LOCK:
            if STATE["state"] != "stopped":
                return
            STATE.update(
                state="running",
                session=session,
                preset=s["preset"],
                step="接管已有会话",
                since=now(),
                last_activity=now(),
            )
        start_tunnel(session, s["port"])


# ---------------------------------------------------------------- web app

@asynccontextmanager
async def lifespan(_app: FastAPI):
    log_to("panel", "colab-ctl starting")
    threading.Thread(target=reconcile, daemon=True).start()
    threading.Thread(target=supervisor, daemon=True).start()
    try:
        yield
    finally:
        kill_bootstrap()
        kill_tunnel()


app = FastAPI(title="colab-ctl", lifespan=lifespan)
STATIC = Path(__file__).parent / "static"


def auth_ok(request: Request) -> bool:
    token = load_settings().get("api_token") or ""
    if not token:
        return True
    got = request.headers.get("x-token") or request.query_params.get("token") or ""
    return hmac.compare_digest(got, token)


def require(request: Request) -> None:
    if not auth_ok(request):
        raise HTTPException(status_code=401, detail="invalid token")


def _safe_settings(s: dict, include_llama_key: bool = False) -> dict:
    out = {k: v for k, v in s.items() if k not in ("api_token", "llama_api_key")}
    if include_llama_key:
        out["llama_api_key"] = s.get("llama_api_key", "")
    out["has_api_token"] = bool(s.get("api_token"))
    return out


def _format_proxy_line(raw: str) -> str:
    try:
        rec = json.loads(raw)
    except Exception:
        return raw
    if not isinstance(rec, dict):
        return raw
    ts = rec.get("ts", "")
    status = rec.get("status", "?")
    label = rec.get("label") or "passthrough"
    model = rec.get("model") or "-"
    mode = "stream" if rec.get("stream") else "sync"
    eff = rec.get("effort_raw")
    en = rec.get("enable_raw")
    ms = rec.get("ms")
    rc = rec.get("reasoning_chars")
    cc = rec.get("content_chars")
    err = rec.get("err")
    parts = [
        f"{ts}",
        f"[{status}]",
        f"{label}",
        f"{model} ({mode})",
        f"raw=(effort={eff}, enable={en})",
    ]
    if rc is not None or cc is not None:
        parts.append(f"out=(think:{rc or 0}, text:{cc or 0})")
    if ms is not None:
        parts.append(f"{ms}ms")
    if err:
        parts.append(f"ERR: {str(err)[:120]}")
    return "  ".join(parts)


@app.get("/api/health")
def api_health() -> dict:
    return {"ok": True}


@app.get("/api/state")
def api_state(request: Request) -> dict:
    require(request)
    s = load_settings()
    st = get_state_snapshot()
    idle = now() - st["last_activity"] if st["last_activity"] else 0
    st["idle_seconds"] = int(idle)
    st["idle_limit"] = s["idle_minutes"] * 60
    st["settings"] = _safe_settings(s, include_llama_key=False)
    st["presets"] = {k: v["label"] for k, v in PRESETS.items()}
    st["presets_meta"] = {
        k: {
            "label": v["label"],
            "model_short": v["model_short"],
            "desc": v["desc"],
            "gpu": v["gpu"],
            "quant": v["quant"],
            "ctx": v["ctx"],
            "np": v["np"],
            "ple_cpu": v["ple_cpu"],
            "kv_type": v["kv_type"],
            "reasoning_mode": v["reasoning_mode"],
            "size_gb": v["size_gb"],
            "vram_hint": v["vram_hint"],
            "speed_hint": v["speed_hint"],
        }
        for k, v in PRESETS.items()
    }
    st["uptime"] = int(now() - st["since"]) if st["since"] else 0
    st["tunnel"] = tunnel_alive()
    # 给客户端的接入参数：面板所在主机的局域网地址（从请求 Host 推断），不是容器的 127.0.0.1
    raw_host = request.headers.get("host") or ""
    hostname = urllib.parse.urlsplit(f"//{raw_host}").hostname or "127.0.0.1"
    host = f"[{hostname}]" if ":" in hostname else hostname
    st["endpoint"] = {
        "base_url": f"http://{host}:{s['port']}/v1",
        "proxy_base_url": f"http://{host}:8091/v1",
        "proxy_port": 8091,
        "api_key": s["llama_api_key"],
        "model": s.get("model_alias", "qwen4-abl"),
        "port": s["port"],
        "reasoning": s.get("reasoning", "high"),
        "ready": bool(st.get("health")),
    }
    return st


@app.get("/api/proxy")
def api_proxy(request: Request) -> dict:
    require(request)
    try:
        with urllib.request.urlopen(f"{PROXY_URL}/proxy/health", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8") or "{}")
        stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
        total = sum(int(v) for v in stats.values() if isinstance(v, (int, float)))
        return {
            "alive": True,
            "upstream_ok": bool(data.get("ok")),
            "upstream": data.get("upstream") or data.get("upstream_error"),
            "reasoning_mode": data.get("reasoning_mode"),
            "stats": stats,
            "total": total,
        }
    except Exception as exc:
        return {
            "alive": False,
            "upstream_ok": False,
            "upstream": str(exc),
            "reasoning_mode": None,
            "stats": {},
            "total": 0,
        }


@app.post("/api/start")
async def api_start(request: Request) -> dict:
    require(request)
    chosen_preset = None
    raw = await request.body()
    if raw and raw.strip():
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            raise HTTPException(status_code=400, detail="body must be valid JSON")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="body must be a JSON object")
        if "preset" in body and body["preset"] is not None:
            if body["preset"] not in PRESETS:
                raise HTTPException(status_code=400, detail="无效的 preset")
            chosen_preset = body["preset"]

    with LOCK:
        if STATE["state"] in ("starting", "running", "stopping"):
            raise HTTPException(status_code=409, detail=f"当前状态 {STATE['state']}")
        if chosen_preset is not None:
            save_settings({"preset": chosen_preset})
        cur_preset = chosen_preset or load_settings()["preset"]
        STATE.update(
            state="starting",
            step="准备启动",
            error="",
            stop_reason="",
            preset=cur_preset,
            since=now(),
            last_activity=now(),
            health=False,
            boot_tail="",
        )
        BOOT_RETRY.update(done=False, n=0)
        TUNNEL_RETRY.update(next=0.0, delay=20)
        TUNNEL_FAILS["n"] = 0
    threading.Thread(target=do_start, daemon=True).start()
    return {"ok": True, "preset": cur_preset}


@app.post("/api/stop")
def api_stop(request: Request) -> dict:
    require(request)
    with LOCK:
        cur = STATE["state"]
        if cur in ("stopped", "stopping"):
            return {"ok": True, "note": f"already {cur}"}
        STATE.update(state="stopping", step="正在停止", stop_reason="manual")
    threading.Thread(target=do_stop, kwargs={"reason": "manual"}, daemon=True).start()
    return {"ok": True}


@app.get("/api/settings")
def api_get_settings(request: Request) -> dict:
    require(request)
    return _safe_settings(load_settings(), include_llama_key=True)


@app.post("/api/settings")
async def api_set_settings(request: Request) -> dict:
    require(request)
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="body must be a JSON object")

    patch: dict = {}
    if "preset" in body:
        if body["preset"] not in PRESETS:
            raise HTTPException(status_code=400, detail="无效的 preset")
        patch["preset"] = body["preset"]

    if "idle_minutes" in body:
        raw_idle = body["idle_minutes"]
        if isinstance(raw_idle, bool):
            raise HTTPException(status_code=400, detail="idle_minutes 必须为整数")
        try:
            idle_val = int(raw_idle)
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="idle_minutes 必须为整数")
        patch["idle_minutes"] = max(1, min(600, idle_val))

    if "auto_stop" in body:
        patch["auto_stop"] = bool(body["auto_stop"])

    if body.get("clear_api_token") is True:
        patch["api_token"] = ""
    elif "api_token" in body:
        tok = str(body["api_token"])
        if tok:
            patch["api_token"] = tok

    if "llama_api_key" in body:
        key = str(body["llama_api_key"]).strip()
        if key:
            if any(ord(c) < 32 for c in key):
                raise HTTPException(status_code=400, detail="llama_api_key 包含非法控制字符")
            patch["llama_api_key"] = key

    if "model_alias" in body:
        alias = str(body["model_alias"]).strip()
        if not alias or len(alias) > 48 or any(ord(c) < 32 for c in alias):
            raise HTTPException(status_code=400, detail="model_alias 须为 1-48 位可见字符")
        patch["model_alias"] = alias

    if "reasoning" in body:
        r_val = str(body["reasoning"])
        if r_val not in ("off", "auto", "low", "medium", "high", "xhigh"):
            raise HTTPException(status_code=400, detail="reasoning 无效")
        patch["reasoning"] = r_val

    if "session_name" in body:
        sname = str(body["session_name"]).strip()
        if not SESSION_RE.match(sname):
            raise HTTPException(
                status_code=400,
                detail="session_name 只能包含字母、数字、下划线或连字符（1-32位）",
            )
        patch["session_name"] = sname

    s = save_settings(patch)
    safe_patch = {
        k: ("***" if k in ("api_token", "llama_api_key") and v else v)
        for k, v in patch.items()
    }
    log_to("panel", f"settings updated {safe_patch}")
    return _safe_settings(s, include_llama_key=True)


@app.get("/api/logs")
def api_logs(request: Request, name: str = "panel", lines: int = 150) -> dict:
    require(request)
    if name not in ("panel", "tunnel", "bootstrap", "proxy"):
        raise HTTPException(status_code=400, detail="bad name")
    count = max(10, min(int(lines), 1000))
    if name == "proxy":
        f = LOGS / "proxy.jsonl"
        raw_lines = _read_tail_lines(f, count)
        formatted = [_format_proxy_line(x) for x in raw_lines if x.strip()]
        return {"name": name, "text": "\n".join(formatted)}
    f = LOGS / f"{name}.log"
    data = _read_tail_lines(f, count)
    return {"name": name, "text": "\n".join(data)}


@app.get("/api/usage")
def api_usage(request: Request, hours: int = 168) -> dict:
    require(request)
    hours_clamped = max(1, min(int(hours), 24 * 90))
    since = now() - hours_clamped * 3600
    c = db()
    rows = c.execute("SELECT ts, balance, rate, state FROM samples WHERE ts > ? ORDER BY ts",
                     (since,)).fetchall()
    month_start = datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
    first = c.execute("SELECT balance FROM samples WHERE ts >= ? AND balance IS NOT NULL ORDER BY ts LIMIT 1",
                      (month_start,)).fetchone()
    avg = c.execute("SELECT AVG(rate) FROM samples WHERE ts >= ? AND rate IS NOT NULL AND rate > 0.05",
                    (month_start,)).fetchone()
    month_rows = c.execute("SELECT ts, rate, state FROM samples WHERE ts >= ? ORDER BY ts",
                           (month_start,)).fetchall()
    c.close()

    runtime_sec = 0.0
    for i in range(1, len(month_rows)):
        p_ts, p_rate, p_state = month_rows[i - 1]
        c_ts = month_rows[i][0]
        if p_state in ("running", "starting") or (p_rate is not None and p_rate > 0.05):
            runtime_sec += min(max(0.0, c_ts - p_ts), 600.0)
    if month_rows:
        l_ts, l_rate, l_state = month_rows[-1]
        if l_state in ("running", "starting") or (l_rate is not None and l_rate > 0.05):
            runtime_sec += min(max(0.0, now() - l_ts), 600.0)

    cur_balance = get_state_snapshot().get("balance")
    spent = None
    if first and cur_balance is not None:
        spent = round(max(0.0, first[0] - cur_balance), 2)
    ref_rate = (avg[0] if avg and avg[0] else 12.35)
    return {"samples": [{"ts": r[0], "balance": r[1], "rate": r[2], "state": r[3]} for r in rows],
            "month_spent": spent,
            "ref_rate": round(ref_rate, 2),
            "month_hours": round(spent / ref_rate, 2) if spent and spent > 0 else None,
            "month_runtime_seconds": int(round(runtime_sec))}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text("utf-8"))


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
