# colab-ctl

把「创建 Colab GPU 会话 → 建 SSH 隧道 → 远程拉起 llama-server → 空闲自动停」这套手工流程
做成一个跟着 NAS 跑的小面板，浏览器点两下就能用。

**面板本身不占 GPU、不烧 compute unit**，只有真正开会话时才计费。

## 组成

| 文件 | 作用 |
|---|---|
| `app/main.py` | FastAPI + 状态机 + 巡检线程（10 s 一次） |
| `app/proxy.py` | 异步思考强度改写代理（8091 → 8090） |
| `app/static/index.html` | 单页运维仪表盘，2 s 智能轮询 |
| `app/entrypoint.sh` | 把 `/secrets` 里的 ssh key / keyring 放进 `$HOME`，守护 8091 & 8099 双进程 |
| `docker-compose.yml` | 8099 控制台、8090 模型端点、8091 改写代理，内置容器健康检查 |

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
| `data/` | 设置 `settings.json`、日志（含 2 MB 自动轮转）、CU 采样 `usage.db`、`home/`（容器内 SSH 密钥与 OAuth keyring 副本） |
| `secrets/` | 只读挂载，进容器后复制到 `$HOME` |
| `tmp/` | 临时文件 |

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 面板存活探针 |
| GET | `/api/state` | 状态、健康、隧道、余额、空闲倒计时、设置、预设元数据 |
| GET | `/api/proxy` | 查询 8091 代理存活与思考强度改写计数 |
| POST | `/api/start` | 异步启动（立即返回，进度看 `step`） |
| POST | `/api/stop` | 异步停止 |
| GET/POST | `/api/settings` | `preset` / `idle_minutes` / `auto_stop` / `reasoning` / `model_alias` / `session_name` / `llama_api_key` / `api_token` |
| GET | `/api/logs?name=panel\|tunnel\|bootstrap\|proxy` | 日志尾巴（支持代理请求格式化视图） |
| GET | `/api/usage?hours=720` | CU 采样与本月消耗 |

## 预设

| key | 硬件 | 模型 & 量化 | 上下文 | 显存 / 速度 | 备注 |
|---|---|---|---|---|---|
| `l4-glm47` | L4 24 GB | GLM-4.7-Flash `IQ4_XS`（16 GB） | 128K | ~20 GB / ~55 tok/s | 日常省 CU 首选，MLA 极省 KV，中文自然，冷启约 1 分钟 |
| `l4-qwen4` | L4 24 GB | Qwen4-35B `UD-Q3_K_XL`（31 GB） | 192K | ~21 GB / ~40 tok/s | 省 CU 长文窗口，PLE 表放 CPU（`-ot per_layer_token_embd=CPU`） |
| `g4-qwen38` | G4 96 GB | Qwen3.8-180B `i1-IQ4_XS`（97 GB） | 256K | ~70 GB / ~75 tok/s | 超长文写作与超长翻译主力，PLE/Engram 放 CPU |
| `g4-glm45` | G4 96 GB | GLM-4.5-Air `Q4_K_M`（74 GB） | 128K | ~84 GB / ~65 tok/s | Tenet-Unslop 去 AI 味微调，中长篇中文小说特化 |

远程引导脚本由面板按预设**现场生成**再 `colab exec -f` 过去：下 llama.cpp（b12977 cuda-12.8）、清理旧 `.gguf` 残留、下载对应模型分片、以 `-np 1 -ctk q8_0 -ctv q8_0 -fa on` 拉起 `llama-server`（其中 Qwen 系传入 `--reasoning-effort`，GLM 系按开关模式传入 `--reasoning on/off`）。`/content` 是临时盘，新会话冷启动时 HF 直连约 1–6 分钟；旧预设名 `l4-q2` / `g4-q8` 会自动迁移到 `l4-qwen4` / `g4-qwen38`。

## 思考强度（实测）

Qwen4-35B-A3B 的 chat 模板（`/props` → `chat_template_caps`）实测结果：

| 取值 | 结果 | 说明 |
|---|---|---|
| `low` / `high` / `xhigh` | ✅ 生效 | 模板只认这三档；`high` 是默认 |
| `minimal` / `medium` / `max` | ❌ HTTP 400 | `reasoning_effort "medium" is not supported by the chat template, supported levels: low, high, xhigh` |
| `none` / `off`（顶层字段） | ⚠️ 200 但被静默忽略 | 渲染仍是 `high`，思考照常发生 |
| `auto` / `on` / 其他任意值 | ❌ HTTP 500 | Jinja `raise_exception('Unexpected reasoning effort ...')` |

**真正关掉思考**只有两条路：

1. 服务端启动参数 `--reasoning off`（面板「思考强度」选 `off` 就是这个）；此时模板渲染
   `Reasoning effort is set to off.` 且预闭合 `<think></think>`，实测 `reasoning_content` 长度 0、
   短问答 78 token / 3.2 s。
2. 客户端按请求发 `"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"}`。

注意两者互斥：服务端带 `--reasoning on --reasoning-effort high` 时，再发 `enable_thinking=false`
会 500（`Conflicting thinking settings`）；服务端 `--reasoning off` 时，客户端发 `low/high/xhigh`
同样 500。所以面板的 `auto` 档是「两个参数都不传」，留给客户端自己决定。

Cherry Studio 的「思考强度：默认/关闭/自动」对这套服务端的实际效果：默认 = 用服务端设置；
**关闭 = 发 `none`，会被静默忽略（仍思考）**；自动 = 发 `auto` 会 500。要做「一键关思考」，
要么把服务端切成 `off`，要么在中间加一层改写 `chat_template_kwargs` 的代理。

## 改写代理（8091）

容器里除了面板（8099）还起了一个薄代理 `app/proxy.py`：`8091 → 127.0.0.1:8090`（容器内的隧道）。
它只改写 `/v1/chat/completions` 的请求体，其它路径原样透传（`/health`、`/props`、`/v1/models`、`/slots`），
SSE 流式响应逐块转发。

| 客户端发来的 | 代理改写为 | 效果 |
|---|---|---|
| `reasoning_effort: none / off / false` 或 `enable_thinking: false` | `chat_template_kwargs:{enable_thinking:false, reasoning_effort:off}` | 真正关思考 |
| `reasoning_effort: auto / default` 或不发 | 不干预 | 用服务端默认 |
| `minimal` / `medium` / `max` | `low` / `high` / `xhigh` | 不再 400/500 |
| `low` / `high` / `xhigh` | 原样转成 kwargs | 正常 |
| 其它未知值 | 丢弃 | 避免 Jinja 500 |

- 响应头 `x-proxy-effort` 会带上本次决策（`off`、`medium->high`、`passthrough` …），排查时看这个最快。
- `GET /proxy/health` 返回上游健康与各决策计数。
- 客户端把 Base URL 填 `http://<NAS>:8091/v1` 即可；直连 `8090` 仍然可用，但就没有改写能力。
- Cherry Studio 的「思考强度：关闭」正是走 `none`，所以必须让它连 8091 才有效。

## 已知边界

- **CU 按会话开机时长计**，不是按 GPU 忙闲；所以「忘了关」是唯一的烧钱方式，空闲自动停就是为它设的。
- Colab 平台侧会残留 SSH 会话，隧道要 `--force` 才能抢回来；但 `--force` 会先杀远端 sshd，紧接着的连接会 `Permission denied (publickey)`。稳态做法是**不带 `--force`**，配 `StrictHostKeyChecking=no` + `-i <key> -o IdentitiesOnly=yes`。
- **`colab ssh` 的密钥是平台侧授权的**：公钥通过 `X-Colab-Ssh-Pubkey` 头带给平台（`colab_cli/commands/ssh.py`），写 VM 里的 `/root/.ssh/authorized_keys` 没用（`colab exec` 在容器命名空间，sshd 在宿主侧）。所以重装环境后要 `sync_pubkey`。
- **`RuntimeError: Connection was lost.`**（引导日志里出现）：Colab 内核偶发掉线，不是模型问题。面板会自动重跑一次 bootstrap（`/content` 还在，几乎不重新下载）；连续两次都掉就点「停止」再点「启动」。
- **`SyntaxWarning: invalid escape sequence '\;'`**：旧引导脚本的 `find ... -exec cp -a {} \;` 在 Python 字符串里会告警，已改成 `-exec cp -a {} DEST/ +`，无副作用。
- `colab exec` 默认 30 s 无输出就超时，长时间任务必须 `--timeout 0`，脚本里要定期 `print` 心跳。
- Drive 挂载（DriveFS）在这种 CLI runtime 上起不来，别指望把模型放 Drive 直读。
- **`colab ssh -s NAME` 在会话不存在时会自动建一个 CPU 会话**（不指定 GPU 就是默认 CPU 档）。
  这个坑踩过一次：隧道对着一个已停止的会话名重连，平台顺手造了个 CPU 会话，计费 0.08 CU/h。
  面板已加防护——起隧道前先 `colab status` 确认会话真的存在，否则直接跳过。
- **`/secrets` 只在 `/data/home` 缺文件时播种**，容器里刷新过的 OAuth token 以 `/data/home` 为准；否则重建容器会把旧 token 盖回去，表现为「需要重新登录 Colab」。
- 一次只能有一个会话：`colab new` 之前必须 `colab stop` 掉旧的。