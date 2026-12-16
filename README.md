# AKI Agent：接入大模型的表格数据分析助手（CLI + Web）

把组员在 `作业2` 中做的 EDA / SHAP 工具升级成一个**能接入大模型的 agent**：

- **LLM 接入**：以 [pi](https://github.com/earendil-works/pi)（`@earendil-works/pi-coding-agent` 1.10.0，与 feynman 相同版本）为内核，支持 **ChatGPT / Codex 订阅登录**（OAuth，服务器上可用设备码），也支持 OpenAI、Anthropic、DeepSeek、Qwen 等 API Key，以及自建的 OpenAI 兼容服务。
- **CLI**：`aki` 命令打开 Codex 式终端界面（流式回答、工具调用、`/model`、`/eda` 等斜杠命令），也支持 `aki -p` 一次性问答。
- **Web**：网页聊天界面，**一次可上传多个数据集**（CSV / TSV / Excel / TXT / MD / JSON），agent 读取并调用分析工具；图表在对话中直接显示，结果可下载。小组共用一个访问口令。可部署在 Linux 服务器（Docker 或 systemd + nginx）。
- **保留作业2 核心功能**：13 个 EDA 工具 + 5 个 SHAP 工具全部迁移，另加文件工具和 `train_model`，共 21 个工具，通过 MCP 提供给模型。

> 结果仅用于课程学习与内部验证，不作临床结论。

## 架构

```
浏览器 ──HTTPS──> nginx ──> aki serve（FastAPI）
                               ├─ 口令登录、会话、多文件上传、文件下载
                               └─ 每个会话一个 `pi --mode rpc` 子进程 ──JSONL──> 事件经 SSE 推给浏览器
终端 ── aki ──> pi 交互界面（TUI）
pi ──stdio MCP──> python -m aki_agent.mcp_server（21 个分析工具，只能访问该会话的工作区）
pi ──> 大模型：ChatGPT/Codex 订阅（openai-codex）或任意 API Key 供应商
```

`aki` 对 pi 的封装方式参考了 feynman（独立配置目录、固定系统提示、skills、斜杠命令模板），但做了收紧：

| 安全措施 | 说明 |
|---|---|
| 只给模型 MCP 工具 | 启动参数 `--tools 'mcp__aki__*'`，pi 内置的 read / bash / edit / write 全部不提供，**模型不能执行代码或读服务器文件** |
| 不加载工作区配置 | `--no-approve --no-context-files --no-extensions -e builtin:mcp --no-skills --no-prompt-templates`，只加载本项目的 skills 与模板 |
| 工作区沙箱 | 工具只接受工作区相对路径，拒绝绝对路径、`..`、指向外部的符号链接；输出固定写到 `outputs/<工具>/` |
| 不加载上传的模型文件 | 反序列化 joblib/pickle 会执行代码，SHAP 工具只接受 `train_model` 在本工作区训练、SHA-256 登记过的模型 |
| Web 防护 | 口令登录 + HMAC 签名的 HttpOnly / SameSite=Strict Cookie、登录失败限速、同源检查、CSP、上传白名单与大小上限、SVG 等非图片文件一律作为下载返回 |

## 工具（模型看到的名字为 `mcp__aki__<工具>`）

| 类别 | 工具 |
|---|---|
| 文件 | `list_files`、`read_text` |
| EDA（作业2） | `preview_table`、`profile_types`、`missingness_matrix`、`littles_mcar`、`viz_balance_ratio`、`viz_feature_importance`、`viz_feature_importance_subtasks`、`viz_correlation`、`viz_distribution_grid`、`viz_grouped_box`、`viz_regression_scatter`、`viz_normality_tests`、`viz_group_difference_tests` |
| 建模（新增） | `train_model`：gbdt / rf / linear，分类或回归，固定超参数 + K 折交叉验证给出样本外指标，模型存入 `models/` |
| SHAP（作业2） | `viz_shap_bar`、`viz_shap_beeswarm`、`viz_shap_heatmap`、`viz_shap_waterfall`、`viz_shap_dependence` |

Skills：`data-exploration`、`shap-interpretation-viz`（改写自作业2）、`aki-workflow`（完整课程流程）。斜杠命令：`/eda`、`/shap`、`/report`。

相对作业2 修复的问题：独立启动时 `No module named 'utils'`、缺少 `mcp` 依赖、无路径校验、SHAP 直接 `joblib.load` 任意文件、`resolve_y` 不支持 Excel、EDA 与 SHAP 互相改写 matplotlib 全局样式、多线程绘图冲突（现为进程内加锁 + 每次调用独立样式）。

## 本地使用

要求：Python ≥ 3.11、Node.js ≥ 22.19。

```bash
git clone <本仓库> aki-agent && cd aki-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
npm ci --ignore-scripts                                 # 安装锁定版本的 pi 运行时

aki setup                     # 生成 ~/.aki-agent/agent（系统提示、skills、MCP 配置）
aki login                     # 默认 openai-codex：浏览器登录 ChatGPT/Codex 订阅
#   服务器/SSH：aki login openai-codex --no-browser   （设备码或粘贴回调 URL）
#   API Key：  aki login deepseek --api-key           （也可 openai、anthropic 等）
aki model list                # 查看可用模型（第一列 provider，第二列 model）
aki model set openai-codex/gpt-6.2-sol   # 换成列表里的任意一个；不设置时 pi 用该服务商的默认模型
aki doctor                    # 检查 Node、pi、Python 依赖、登录状态、MCP 工具

cd /path/to/your/data && aki  # 在当前目录打开 Codex 式终端 agent
aki -p "看看 aki.xlsx，目标列是 y，做一个 EDA" -w /path/to/data   # 一次性问答
```

终端模式下工作区就是当前目录（会自动创建 `uploads/ outputs/ models/`）；数据可以放在任意子目录，对话记录在 `.aki-sessions/`。

启动网页（本机）：

```bash
aki serve                     # http://127.0.0.1:8000（仅本机时可不设口令）
AKI_WEB_TOKEN=口令 aki serve --host 0.0.0.0 --port 8000   # 对外监听必须设置口令
```

## Linux 服务器部署

### Docker（推荐）

```bash
cd deploy
cp .env.example .env          # 设置 AKI_WEB_TOKEN（长随机字符串）等
docker compose up -d --build
docker compose exec aki aki login openai-codex --no-browser   # 只需一次，令牌保存在 aki-home 卷
docker compose exec aki aki model list
docker compose exec aki aki model set openai-codex/gpt-6.2-sol   # 列表中任选
docker compose exec aki aki doctor
```

容器只在 `127.0.0.1:8000` 监听，用 `deploy/nginx.conf` 做 HTTPS 反向代理（已关闭 SSE 缓冲、放宽上传大小）。数据在 `aki-data` 卷，登录令牌在 `aki-home` 卷。

### 不用 Docker

以 Ubuntu 24.04（自带 Python 3.12、nginx 1.24）为例，以下步骤已在 WSL 中实测：

```bash
# Node 22（NodeSource apt 源）、venv、中文字体、nginx
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key | sudo gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg
echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" | sudo tee /etc/apt/sources.list.d/nodesource.list
sudo apt-get update && sudo apt-get install -y nodejs python3-venv fonts-noto-cjk nginx

# 服务用户、数据目录、代码
sudo useradd --create-home --shell /bin/bash aki
sudo install -d -o aki -g aki -m 0750 /var/lib/aki-agent
sudo install -d -o aki -g aki -m 0700 /home/aki/.aki-agent
sudo git clone https://github.com/ciallosoft-art/aki-agent.git /opt/aki-agent
cd /opt/aki-agent && sudo npm ci --ignore-scripts
sudo python3 -m venv .venv && sudo .venv/bin/pip install .

# 配置（注释必须单独成行：systemd 不会去掉值后面的 "# ..."）
sudo cp deploy/.env.example /etc/aki-agent.env && sudo nano /etc/aki-agent.env      # 设置 AKI_WEB_TOKEN
sudo chown root:aki /etc/aki-agent.env && sudo chmod 640 /etc/aki-agent.env

# 登录、选模型、启动
sudo -u aki -H /opt/aki-agent/.venv/bin/aki login openai-codex --no-browser
sudo -u aki -H /opt/aki-agent/.venv/bin/aki model set openai-codex/gpt-6.2-sol
sudo -u aki -H /opt/aki-agent/.venv/bin/aki doctor
sudo cp deploy/aki-agent.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl enable --now aki-agent
```

nginx：把 `deploy/nginx.conf` 改好域名和证书路径后放到 `/etc/nginx/sites-available/` 并链接到 `sites-enabled/`，`sudo nginx -t && sudo systemctl reload nginx`。

在 WSL 中运行时注意：没有打开的 WSL 终端时，WSL 会在空闲后关停发行版，服务随之停止（下次进入时会自动启动）。长期运行请保持一个 WSL 会话，或在 `%UserProfile%\.wslconfig` 中调整 `vmIdleTimeout`。

### 配置项（环境变量）

| 变量 | 默认值 | 作用 |
|---|---|---|
| `AKI_WEB_TOKEN` | 空 | 网页访问口令；为空时 `aki serve` 只允许本机监听 |
| `AKI_COOKIE_SECURE` | 0 | HTTPS 部署时设为 1 |
| `AKI_DATA_DIR` | `./data` | 会话数据目录 |
| `AKI_AGENT_HOME` | `~/.aki-agent/agent` | pi 配置目录（auth.json、settings、skills） |
| `AKI_MODEL` | 空 | 强制网页会话使用的模型 `provider/model` |
| `AKI_MAX_UPLOAD_MB` / `AKI_MAX_SESSION_MB` | 50 / 500 | 单文件 / 单会话上限 |
| `AKI_MAX_PI` / `AKI_PI_IDLE_SECONDS` | 4 / 1800 | 同时运行的 agent 进程数 / 空闲回收秒数 |
| `AKI_WEB_INTRO` | 1 | 新会话第一次打开时由 agent 实时生成开场介绍（每个会话一次，消耗一次模型调用）；设为 0 关闭 |
| `AKI_NODE`、`AKI_PI_CLI`、`AKI_HOME` | 自动查找 | Node 与 pi 位置 |

### 关于订阅账号

ChatGPT / Codex 订阅属于个人账号，用量计入该账号的额度。通过网页让小组多人共用一个订阅可能不符合 OpenAI 的使用条款；多人长期使用建议改用 API Key（`aki login <provider> --api-key`）。

## 给其他客户端使用工具

分析工具本身是标准 MCP 服务器，可以直接接到 Codex CLI 等客户端：

```bash
codex mcp add aki -- python -m aki_agent.mcp_server --workspace /path/to/data
```

## 测试

```bash
pytest -q
```

- 工具层：沙箱、全部 EDA 工具、`train_model` → SHAP、篡改或未登记的模型会被拒绝。
- MCP：通过 stdio 列出 21 个工具并调用。
- Web：登录与限速、跨站请求、多文件上传与限制、路径穿越、SSE 聊天、忙碌与中止、历史重建（用 `tests/fake_pi.py` 模拟 pi，无需 Node）。
- 端到端（需 Node 与 `npm ci`）：真实 pi + `tests/fake_llm.py`（脚本化的 OpenAI 兼容服务）+ MCP 工具，并断言模型只看到 `mcp__aki__*` 工具。

真实大模型的验证需要先 `aki login`。

## 目录

```
aki_agent/
  tools/          作业2 工具（eda_core、eda_plotting、shap_plotting、common/）+ workspace 沙箱 + modeling + registry
  mcp_server.py   MCP stdio 服务器
  pi_runtime.py   定位 Node/pi、生成配置目录与 pi 启动参数
  cli.py          aki 命令
  web/            FastAPI 后端（app、rpc_bridge、sessions、auth）与前端 static/
  agent_home/     SYSTEM.md、settings.json、skills/、prompts/
deploy/           Dockerfile、docker-compose.yml、.env.example、aki-agent.service、nginx.conf
tests/            pytest；fake_pi.py、fake_llm.py；data/aki.xlsx
```
