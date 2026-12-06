#!/bin/bash
set -euo pipefail

export HOME=/data/home
export XDG_CONFIG_HOME=/data/config
export XDG_DATA_HOME=/data/home/.local/share
export XDG_CACHE_HOME=/data/home/.cache
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

mkdir -p "$HOME/.ssh" "$HOME/.local/share/python_keyring" \
         /data/logs /data/tmp /data/config

# 只在目标不存在时从 /secrets 播种：容器里刷新过的 OAuth token 必须留在 /data/home，
# 否则每次重建容器都会被旧的 /secrets 副本覆盖，表现为「OAuth token 失效，需要重新登录」。
seed() {
  if [ -f "$1" ] && [ ! -f "$2" ]; then
    install -m "$3" "$1" "$2"
    echo "[entrypoint] seeded $2 from $1"
  fi
}

seed /secrets/id_ed25519     "$HOME/.ssh/id_ed25519" 600
seed /secrets/id_ed25519.pub "$HOME/.ssh/id_ed25519.pub" 644
seed /secrets/keyring_pass.cfg "$HOME/.local/share/python_keyring/keyring_pass.cfg" 600
seed /secrets/known_hosts    "$HOME/.ssh/known_hosts" 600

if [ -f /secrets/keyring_pass.cfg ] && ! cmp -s /secrets/keyring_pass.cfg \
     "$HOME/.local/share/python_keyring/keyring_pass.cfg"; then
  echo "[entrypoint] note: /data/home 里的 keyring 与 /secrets 不同（以 /data/home 为准）"
fi

echo "[entrypoint] colab: $(command -v colab || echo missing)  data: /data"

PROXY_PID=""
MAIN_PID=""

cleanup() {
  local sig="${1:-TERM}"
  for pid in "$PROXY_PID" "$MAIN_PID"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -s "$sig" "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}

trap 'cleanup TERM; exit 143' TERM
trap 'cleanup INT; exit 130' INT

# 8091 = 思考强度改写代理（客户端 → 代理 → 127.0.0.1:8090 的隧道）
uvicorn proxy:app --host 0.0.0.0 --port 8091 --app-dir /app --log-level warning &
PROXY_PID=$!

uvicorn main:app --host 0.0.0.0 --port 8099 --app-dir /app &
MAIN_PID=$!

# 任一核心进程异常退出即终止另一进程并让容器管理器重启
set +e
wait -n "$PROXY_PID" "$MAIN_PID"
rc=$?
set -e
echo "[entrypoint] child exited with rc=$rc, shutting down" >&2
cleanup TERM
exit "${rc:-1}"
