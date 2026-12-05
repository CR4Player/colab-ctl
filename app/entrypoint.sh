#!/bin/sh
set -e

export HOME=/data/home
export XDG_CONFIG_HOME=/data/config
export XDG_DATA_HOME=/data/home/.local/share
export XDG_CACHE_HOME=/data/home/.cache
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

mkdir -p "$HOME/.ssh" "$HOME/.local/share/python_keyring" \
         /data/logs /data/tmp /data/config

if [ -f /secrets/id_ed25519 ]; then
  install -m 600 /secrets/id_ed25519 "$HOME/.ssh/id_ed25519"
fi
if [ -f /secrets/id_ed25519.pub ]; then
  install -m 644 /secrets/id_ed25519.pub "$HOME/.ssh/id_ed25519.pub"
fi
if [ -f /secrets/keyring_pass.cfg ]; then
  install -m 600 /secrets/keyring_pass.cfg "$HOME/.local/share/python_keyring/keyring_pass.cfg"
fi
if [ -f /secrets/known_hosts ]; then
  install -m 600 /secrets/known_hosts "$HOME/.ssh/known_hosts"
fi

echo "[entrypoint] colab: $(command -v colab || echo missing)  data: /data"
# 8091 = 思考强度改写代理（客户端 → 代理 → 127.0.0.1:8090 的隧道）
uvicorn proxy:app --host 0.0.0.0 --port 8091 --app-dir /app --log-level warning &
exec uvicorn main:app --host 0.0.0.0 --port 8099 --app-dir /app
