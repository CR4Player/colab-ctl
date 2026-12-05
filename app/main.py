"""colab-ctl — 本机 Colab GPU 会话控制台。

把「创建 Colab 会话 → 建 SSH 隧道 → 远程拉起 llama-server → 空闲自动停」这套
手工流程做成一个带网页的面板。面板本身不占 GPU，不烧 CU。
"""
from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------- paths

DATA = Path(os.environ.get("CTL_DATA", "/data"))
LOGS = DATA / "logs"
TMP = DATA / "tmp"
HOME = DATA / "home"
for _d in (DATA, LOGS, TMP, HOME, DATA / "config"):
    _d.mkdir(parents=True, exist_ok=True)

SETTINGS_PATH = DATA / "settings.json"
DB_PATH = DATA / "usage.db"

DEFAULTS = {
    "preset": "l4-q2",
    "idle_minutes": 15,
    "auto_stop": True,
    "api_token": "",
    "llama_api_key": "qwen4-local-2026",
    "model_alias": "qwen4-abl",
    "reasoning": "high",  # off | auto | low | high | xhigh（实测模板档位）
    "session_name": "ctl",
    "port": 8090,
}

PRESETS = {
    "l4-q2": {
        "label": "L4 24GB × Q2_K_XL（26 GB）",
        "gpu": "L4",
        "quant": "UD-Q2_K_XL",
        "ctx": 32768,
        "np": 1,
        "ple_cpu": True,
        "shards": [
            ("Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf", 16161538144),
            ("Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00002-of-00002.gguf", 11520258240),
        ],
    },
    "g4-q8": {
        "label": "G4 96GB × Q8_K_XL（62 GB）",
        "gpu": "G4",
        "quant": "UD-Q8_K_XL",
        "ctx": 65536,
        "np": 2,
        "ple_cpu": False,
        "shards": [
            ("Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf", 40530169952),
            ("Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00002-of-00002.gguf", 21760487616),
        ],
    },
}

HF_REPO = "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main"
LLAMA_REL = "https://github.com/ggml-org/llama.cpp/releases/download/b12977"

# ---------------------------------------------------------------- state

LOCK = threading.RLock()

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
TUNNEL_RETRY: dict = {"next": 0.0, "delay": 20}
TUNNEL_FAILS: dict = {"n": 0}
CLI_LOCK = threading.Lock()


def now() -> float:
    return time.time()


def load_settings() -> dict:
    s = dict(DEFAULTS)
    if SETTINGS_PATH.exists():
        try:
            s.update(json.loads(SETTINGS_PATH.read_text("utf-8")))
        except Exception:
            pass
    return s


def save_settings(patch: dict) -> dict:
    s = load_settings()
    for k, v in patch.items():
        if k in DEFAULTS:
            s[k] = v
    SETTINGS_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=2), "utf-8")
    return s


def set_state(**kw) -> None:
    with LOCK:
        STATE.update(kw)


def log_to(name: str, msg: str) -> None:
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}\n"
    with open(LOGS / f"{name}.log", "a", encoding="utf-8") as f:
        f.write(line)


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
    p = TUNNEL_PROC
    return bool(p and p.poll() is None)


def start_tunnel(session: str, port: int) -> bool:
    global TUNNEL_PROC
    # 关键防护：colab ssh -s NAME 在会话不存在时会「顺手建一个 CPU 会话」，
    # 那样会白烧 CU。所以先确认会话真的在，再起隧道。
    rc, out = run_cli(["status"], 90)
    if session not in out:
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
    logf = open(LOGS / "tunnel.log", "ab", buffering=0)
    logf.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} start tunnel {session}\n".encode())
    try:
        TUNNEL_PROC = subprocess.Popen(cmd, env=cli_env(), stdout=logf,
                                       stderr=subprocess.STDOUT, start_new_session=True)
    except Exception as e:  # pragma: no cover
        log_to("panel", f"tunnel spawn failed: {e}")
        return False
    time.sleep(3)
    ok = tunnel_alive()
    log_to("panel", f"tunnel started ok={ok} pid={TUNNEL_PROC.pid}")
    return ok


def kill_tunnel() -> None:
    global TUNNEL_PROC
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
    return f'''import os, subprocess, time, urllib.request
QUANT = {preset["quant"]!r}
CTX = {preset["ctx"]}
NP = {preset["np"]}
PLE_CPU = {preset["ple_cpu"]!r}
APIKEY = {s["llama_api_key"]!r}
ALIAS = {s.get("model_alias", "qwen4-abl")!r}
REASONING = {s.get("reasoning", "high")!r}
# off   -> --reasoning off（模板 effort 直接为 off，预闭合 <think>）
# auto  -> 两个参数都不传，交给会话/模板默认（等于 high，但允许客户端自行发 enable_thinking=false）
# low/high/xhigh -> 实测模板支持的档位
if REASONING == "off":
    REASON_ARGS = ["--reasoning", "off"]
elif REASONING in ("low", "high", "xhigh"):
    REASON_ARGS = ["--reasoning", "on", "--reasoning-effort", REASONING]
else:
    REASON_ARGS = []
PORT = {s["port"]}
SHARDS = [{shards}]
HF = {HF_REPO!r}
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
    sh('curl -L --fail -sS -o "%s" "%s"' % (out, url))
    got = os.path.getsize(out) if os.path.exists(out) else 0
    ok = (size is None) or (got == size)
    say("size", got, "expected", size, "ok", ok)
    return ok

os.makedirs(LL, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

if not os.path.exists(LLDIR + "/llama-server"):
    say("fetch llama.cpp runtime")
    dl(REL + "/llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", LL + "/llama.tgz")
    dl(REL + "/cudart-llama-b12977-bin-ubuntu-cuda-12.8-x64.tar.gz", LL + "/cudart.tgz")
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

for name, size in SHARDS:
    dl(HF + "/" + QUANT + "/" + name, MODELS + "/" + name, size)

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
if PLE_CPU:
    cmd += ["-ot", "per_layer_token_embd=CPU"]

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LLDIR + ":/usr/lib64-nvidia"
lf = open("/content/server.log", "w")
subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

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
    say("ready:", QUANT, "ctx", CTX, "np", NP)
'''


def start_bootstrap(session: str, preset_key: str, s: dict) -> None:
    global BOOT_PROC
    kill_bootstrap()
    src = bootstrap_src(PRESETS[preset_key], s)
    path = TMP / f"bootstrap_{preset_key}.py"
    path.write_text(src, "utf-8")
    logf = open(LOGS / "bootstrap.log", "ab", buffering=0)
    logf.write(f"\n=== {datetime.now().isoformat(timespec='seconds')} bootstrap {preset_key} session={session}\n".encode())
    BOOT_PROC = subprocess.Popen(
        ["colab", "exec", "-f", str(path), "--timeout", "0"],
        env=cli_env(), stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
    )
    log_to("panel", f"bootstrap spawned pid={BOOT_PROC.pid}")


def kill_bootstrap() -> None:
    global BOOT_PROC
    p, BOOT_PROC = BOOT_PROC, None
    if p and p.poll() is None:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception:
            pass


def boot_died_kernel() -> bool:
    """引导进程退出且日志显示是内核连接丢失（不是普通报错）→ 值得重跑一次。"""
    p = BOOT_PROC
    if p is None or p.poll() is None:
        return False
    f = LOGS / "bootstrap.log"
    if not f.exists():
        return False
    try:
        tail = f.read_text("utf-8", errors="replace")[-6000:]
    except Exception:
        return False
    return ("Connection was lost" in tail) or ("Kernel died" in tail)


def boot_tail(n: int = 6) -> str:
    f = LOGS / "bootstrap.log"
    if not f.exists():
        return ""
    lines = f.read_text("utf-8", errors="replace").splitlines()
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
    try:
        c = db()
        c.execute("INSERT INTO samples VALUES (?,?,?,?)",
                  (now(), u["balance"], u["rate"], STATE["state"]))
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
    key = s["preset"]
    preset = PRESETS[key]
    session = s["session_name"]
    try:
        set_state(state="starting", step="创建 Colab 会话", error="", session=session,
                  preset=key, since=now(), stop_reason="", health=False,
                  last_activity=now())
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
        BOOT_RETRY.update(done=False, n=0)
        start_bootstrap(session, key, s)

        set_state(state="running", step="等待模型就绪", health=False, last_activity=now())
        log_to("panel", "session running")
    except Exception as e:
        log_to("panel", f"start failed: {e}")
        set_state(state="error", step="启动失败", error=str(e))


def do_stop(reason: str = "manual") -> None:
    s = load_settings()
    session = STATE.get("session") or s["session_name"]
    set_state(state="stopping", step="关闭隧道", stop_reason=reason)
    log_to("panel", f"stop reason={reason} session={session}")
    kill_bootstrap()
    kill_tunnel()
    set_state(step="终止 Colab 会话")
    rc, out = run_cli(["stop", "-s", session], 300)
    log_to("panel", f"stop rc={rc}: {out[-200:]}")
    set_state(state="stopped", step="", health=False, since=now())
    record_usage()


def tick() -> None:
    st = STATE["state"]
    s = load_settings()
    if st == "running":
        port = s["port"]
        health = probe_health(port)
        STATE["health"] = health
        if health:
            if probe_activity(port, s["llama_api_key"]):
                STATE["last_activity"] = now()
            idle = now() - STATE["last_activity"]
            if s["auto_stop"] and idle > s["idle_minutes"] * 60:
                log_to("panel", f"idle {int(idle)}s > {s['idle_minutes']}min, auto stop")
                do_stop(reason="idle")
                return
        elif boot_tail():
            STATE["boot_tail"] = boot_tail()
        if not health and not BOOT_RETRY["done"] and boot_died_kernel():
            # Colab 内核偶发 "Connection was lost."：/content 还在，重跑只补隧道后那段，几乎不下载
            BOOT_RETRY.update(done=True, n=BOOT_RETRY["n"] + 1)
            log_to("panel", "bootstrap died with 'Connection was lost', retrying once")
            set_state(step="内核掉线，自动重跑引导（复用已下载文件）")
            try:
                start_bootstrap(STATE.get("session") or s["session_name"], s["preset"], s)
            except Exception as e:
                log_to("panel", f"bootstrap retry failed: {e}")
        if not tunnel_alive():
            if now() < TUNNEL_RETRY["next"]:
                return
            log_to("panel", f"tunnel died, restarting (delay={TUNNEL_RETRY['delay']}s)")
            set_state(step="隧道断开，重连中")
            try:
                sync_pubkey(STATE.get("session") or s["session_name"])
            except Exception as e:
                log_to("panel", f"pubkey resync failed: {e}")
            ok = start_tunnel(STATE.get("session") or s["session_name"], port)
            if ok:
                TUNNEL_RETRY.update(next=0.0, delay=20)
                TUNNEL_FAILS["n"] = 0
            else:
                TUNNEL_FAILS["n"] += 1
                TUNNEL_RETRY.update(next=now() + TUNNEL_RETRY["delay"],
                                    delay=min(180, TUNNEL_RETRY["delay"] * 2))
                if TUNNEL_FAILS["n"] >= 4:
                    set_state(state="error", step="隧道重连失败",
                              error="连续多次重连失败：先在面板点「停止」，再点「启动」。"
                                    "如果是刚换过会话，这是 host key 变更导致的，重启面板容器即可。")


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
        set_state(state="error", step="需要登录 Colab",
                  error="OAuth token 不可用：在 NAS 上跑 colab 登录后，把 "
                        "~/.local/share/python_keyring/keyring_pass.cfg 覆盖到 "
                        "/volume1/docker/colab-ctl/secrets/ 再重启容器")
        return
    if rc == 0 and "no active sessions" not in out.lower():
        session = STATE.get("session") or s["session_name"]
        set_state(state="running", session=session, preset=s["preset"],
                  step="接管已有会话", since=now(), last_activity=now())
        start_tunnel(session, s["port"])


# ---------------------------------------------------------------- web app

app = FastAPI(title="colab-ctl")
STATIC = Path(__file__).parent / "static"


def auth_ok(request: Request) -> bool:
    token = load_settings().get("api_token") or ""
    if not token:
        return True
    got = request.headers.get("x-token") or request.query_params.get("token") or ""
    return got == token


def require(request: Request) -> None:
    if not auth_ok(request):
        raise HTTPException(status_code=401, detail="invalid token")


@app.on_event("startup")
def _startup() -> None:
    log_to("panel", "colab-ctl starting")
    threading.Thread(target=reconcile, daemon=True).start()
    threading.Thread(target=supervisor, daemon=True).start()


@app.get("/api/health")
def api_health() -> dict:
    return {"ok": True}


@app.get("/api/state")
def api_state(request: Request) -> dict:
    require(request)
    s = load_settings()
    with LOCK:
        st = dict(STATE)
    idle = now() - st["last_activity"] if st["last_activity"] else 0
    st["idle_seconds"] = int(idle)
    st["idle_limit"] = s["idle_minutes"] * 60
    st["settings"] = {k: v for k, v in s.items() if k != "llama_api_key"}
    st["presets"] = {k: v["label"] for k, v in PRESETS.items()}
    st["uptime"] = int(now() - st["since"]) if st["since"] else 0
    st["tunnel"] = tunnel_alive()
    # 给客户端的接入参数：面板所在主机的局域网地址（从请求 Host 推断），不是容器的 127.0.0.1
    host = (request.headers.get("host") or "").split(":")[0] or "127.0.0.1"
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


@app.post("/api/start")
def api_start(request: Request) -> dict:
    require(request)
    with LOCK:
        if STATE["state"] in ("starting", "running", "stopping"):
            raise HTTPException(status_code=409, detail=f"当前状态 {STATE['state']}")
    threading.Thread(target=do_start, daemon=True).start()
    return {"ok": True}


@app.post("/api/stop")
def api_stop(request: Request) -> dict:
    require(request)
    with LOCK:
        if STATE["state"] == "stopped":
            return {"ok": True, "note": "already stopped"}
    threading.Thread(target=do_stop, kwargs={"reason": "manual"}, daemon=True).start()
    return {"ok": True}


@app.get("/api/settings")
def api_get_settings(request: Request) -> dict:
    require(request)
    return load_settings()


@app.post("/api/settings")
async def api_set_settings(request: Request) -> dict:
    require(request)
    body = await request.json()
    patch = {}
    if "preset" in body and body["preset"] in PRESETS:
        patch["preset"] = body["preset"]
    if "idle_minutes" in body:
        patch["idle_minutes"] = max(1, min(600, int(body["idle_minutes"])))
    if "auto_stop" in body:
        patch["auto_stop"] = bool(body["auto_stop"])
    if "api_token" in body:
        patch["api_token"] = str(body["api_token"])
    if "llama_api_key" in body and str(body["llama_api_key"]).strip():
        patch["llama_api_key"] = str(body["llama_api_key"]).strip()
    if "model_alias" in body and str(body["model_alias"]).strip():
        patch["model_alias"] = str(body["model_alias"]).strip()[:48]
    if "reasoning" in body and str(body["reasoning"]) in ("off", "auto", "low", "high", "xhigh"):
        patch["reasoning"] = str(body["reasoning"])
    if "session_name" in body and str(body["session_name"]).strip():
        patch["session_name"] = str(body["session_name"]).strip()[:32]
    s = save_settings(patch)
    log_to("panel", f"settings updated {patch}")
    return s


@app.get("/api/logs")
def api_logs(request: Request, name: str = "panel", lines: int = 150) -> dict:
    require(request)
    if name not in ("panel", "tunnel", "bootstrap"):
        raise HTTPException(status_code=400, detail="bad name")
    f = LOGS / f"{name}.log"
    if not f.exists():
        return {"name": name, "text": ""}
    data = f.read_text("utf-8", errors="replace").splitlines()
    return {"name": name, "text": "\n".join(data[-max(10, min(lines, 1000)):])}


@app.get("/api/usage")
def api_usage(request: Request, hours: int = 168) -> dict:
    require(request)
    since = now() - hours * 3600
    c = db()
    rows = c.execute("SELECT ts, balance, rate, state FROM samples WHERE ts > ? ORDER BY ts",
                     (since,)).fetchall()
    month_start = datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
    first = c.execute("SELECT balance FROM samples WHERE ts >= ? AND balance IS NOT NULL ORDER BY ts LIMIT 1",
                      (month_start,)).fetchone()
    avg = c.execute("SELECT AVG(rate) FROM samples WHERE ts >= ? AND rate IS NOT NULL AND rate > 0.05",
                    (month_start,)).fetchone()
    c.close()
    spent = None
    if first and STATE["balance"] is not None:
        spent = round(max(0.0, first[0] - STATE["balance"]), 2)
    ref_rate = (avg[0] if avg and avg[0] else 12.35)
    return {"samples": [{"ts": r[0], "balance": r[1], "rate": r[2], "state": r[3]} for r in rows],
            "month_spent": spent,
            "ref_rate": round(ref_rate, 2),
            "month_hours": round(spent / ref_rate, 2) if spent and spent > 0 else None}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text("utf-8"))


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

