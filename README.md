# colab-ctl

把「创建 Colab GPU 会话 → 建 SSH 隧道 → 远程拉起 llama-server → 空闲自动停」这套手工流程
做成一个跟着 NAS 跑的小面板，浏览器点两下就能用。

**面板本身不占 GPU、不烧 compute unit**，只有真正开会话时才计费。

## 组成

| 文件 | 作用 |
|---|---|
| `app/main.py` | FastAPI + 状态机 + 巡检线程（10 s 一次） |
| `app/static/index.html` | 单页控制台，2 s 轮询 |
| `app/entrypoint.sh` | 把 `/secrets` 里的 ssh key / keyring 放进 `$HOME`，再起 uvicorn |
| `docker-compose.yml` | 8099 控制台、8090 模型端点 |

## 状态机

```
stopped ──start──▶ starting ──▶ running ──idle/manual──▶ stopping ──▶ stopped
                      │                                          
                      └──失败──▶ error ──start──▶ starting
```

`running` 期间巡检线程负责三件事：探 `/health`、用 `/slots` 的 `is_processing` 判断有没有在生成、
隧道断了自动重连。空闲超过阈值（默认 **15 分钟**，可改）就自动 `colab stop`。

## 部署

### 方式一：直接从 GHCR 拉镜像（群晖 / 任意 Docker 主机）

每次推送到 `main`，GitHub Actions 会构建 `linux/amd64` 镜像并推到
`ghcr.io/cr4player/colab-ctl:latest`。

```sh
mkdir -p /volume3/docker/colab-ctl && cd /volume3/docker/colab-ctl
# 把 docker-compose.yaml 和 secrets/ 放进来，然后：
docker compose up -d
```

群晖的 Container Manager：**项目 → 新增 → 选择 `/volume3/docker/colab-ctl` 下的
`docker-compose.yaml`** 即可，端口 8099（面板）/ 8090（模型端点）。

### 方式二：本机构建

```sh
cd colab-ctl
docker compose up -d --build
```

首次部署前需要两个文件放 `secrets/`：

- `secrets/id_ed25519` / `id_ed25519.pub`：NAS 上 `~/.ssh/` 里那把 key（`colab ssh` 要用）
- `secrets/keyring_pass.cfg`：`~/.local/share/python_keyring/keyring_pass.cfg`，里面是 Colab OAuth token

代码里没有把 token 打进镜像，全靠这两个文件挂进去；`.gitignore` 里也排除了 `secrets/` 和 `data/`。

## 目录约定

| 路径 | 内容 |
|---|---|
| `data/` | 会话状态 `sessions.json`、日志、CU 采样、`home/`（容器内 SSH 密钥副本） |
| `secrets/` | 只读挂载，进容器后复制到 `$HOME` |
| `tmp/` | 临时文件 |

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/state` | 状态、健康、余额、空闲倒计时、设置 |
| POST | `/api/start` | 异步启动（立即返回，进度看 `step`） |
| POST | `/api/stop` | 异步停止 |
| GET/POST | `/api/settings` | `preset` / `idle_minutes` / `auto_stop` / `api_token` |
| GET | `/api/logs?name=panel\|tunnel\|bootstrap` | 日志尾巴 |
| GET | `/api/usage?hours=720` | CU 采样与本月消耗 |

## 预设

| key | 硬件 | 量化 | 显存 | 备注 |
|---|---|---|---|---|
| `l4-q2` | L4 24 GB | UD-Q2_K_XL（26 GB） | ~16 GB | PLE 表留 CPU（`-ot per_layer_token_embd=CPU`），实测 45 tok/s |
| `g4-q8` | G4 96 GB | UD-Q8_K_XL（62 GB） | ~39 GB | 全进显存，实测 125 tok/s |

远程引导脚本由面板按预设**现场生成**再 `colab exec -f` 过去：下 llama.cpp（b12977 cuda-12.8）、
下两个 GGUF 分片、起 `llama-server`。`/content` 是临时盘，所以每次新会话都会重下一遍
（HF 直连 90–140 MB/s，Q8 约 7 分钟，Q2 约 4 分钟）。

## 已知边界

- **CU 按会话开机时长计**，不是按 GPU 忙闲；所以「忘了关」是唯一的烧钱方式，空闲自动停就是为它设的。
- Colab 平台侧会残留 SSH 会话，隧道重连必须带 `--force`，否则报 `HTTP 429 already-active`。
- `colab exec` 默认 30 s 无输出就超时，长时间任务必须 `--timeout 0`，脚本里要定期 `print` 心跳。
- Drive 挂载（DriveFS）在这种 CLI runtime 上起不来，别指望把模型放 Drive 直读。
- **`colab ssh -s NAME` 在会话不存在时会自动建一个 CPU 会话**（不指定 GPU 就是默认 CPU 档）。
  这个坑踩过一次：隧道对着一个已停止的会话名重连，平台顺手造了个 CPU 会话，计费 0.08 CU/h。
  面板已加防护——起隧道前先 `colab status` 确认会话真的存在，否则直接跳过。
- 一次只能有一个会话：`colab new` 之前必须 `colab stop` 掉旧的。
