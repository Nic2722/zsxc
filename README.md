# zsxc

基于 **FastAPI + LangChain** 的多轮对话服务。统一封装 OpenAI 兼容接口（千问 DashScope、自建/第三方网关），
对外提供非流式 JSON 与 SSE 流式两种响应，服务端按 `session_id` 维护会话上下文。

## 特性

- **多轮上下文**：服务端会话表，客户端只需带一个 `session_id`
- **双响应模式**：`POST /chat` 拿完整结果，`POST /chat/stream` 拿增量 token
- **多模型路由**：环境变量声明模型池，请求体里按别名切换
- **全异步**：`ainvoke` / `astream`，不阻塞事件循环
- **流式安全**：单会话串行锁 + 失败回滚，异常不会污染历史
- **零硬编码密钥**：凭证全部来自 `.env`

## 快速开始

```bash
git clone https://github.com/Nic2722/zsxc.git
cd zsxc

uv venv && uv sync          # 依赖与版本锁定来自 uv.lock

# 不使用 uv 时
pip install fastapi "uvicorn[standard]" python-dotenv langchain-openai

cp .env.example .env        # 填入 API Key
```

启动：

```bash
PYTHONUTF8=1 .venv/Scripts/python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

- OpenAPI 文档：<http://127.0.0.1:8000/docs>
- 健康检查：`GET /health`

> Windows 下用 `python -m uvicorn` 而非 `.venv/Scripts/uvicorn.exe`；
> `PYTHONUTF8=1` 避免非 ASCII 输出触发 GBK 编码错误。

## 配置

所有配置通过环境变量注入，支持 `.env` 文件（`python-dotenv`）。

### 全局

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHAT_MODELS` | — | 逗号分隔的模型别名列表，**必填** |
| `CHAT_DEFAULT_MODEL` | `CHAT_MODELS` 首项 | 请求未指定 `model` 时使用 |
| `CHAT_SYSTEM_PROMPT` | 内置中文助手提示 | 新会话首条 `system` 消息 |
| `CHAT_MAX_HISTORY_MESSAGES` | `20` | 单会话保留的最大轮数，超出裁剪最早的历史 |
| `CHAT_TIMEOUT_SECONDS` | `120` | 上游请求超时 |

### 模型池

每个别名 `X` 对应一组 `MODEL_X_*` 变量，直接映射到 `ChatOpenAI` 构造参数：

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `MODEL_X_API_KEY` | ✓ | 缺失时服务启动即报错 |
| `MODEL_X_NAME` | | 上游模型名，默认取别名 `X` |
| `MODEL_X_BASE_URL` | | OpenAI 兼容端点；留空走官方地址 |
| `MODEL_X_LABEL` | | 展示名，用于 `/health` |
| `MODEL_X_TEMPERATURE` | `1.0` | 采样温度 |
| `MODEL_X_TOP_P` | `0.9` | 核采样 |
| `MODEL_X_MAX_TOKENS` | `2048` | 单次回复上限 |
| `MODEL_X_ENABLE_THINKING` | `false` | 仅对模型名以 `qwen` 开头的上游生效 |

示例：

```dotenv
CHAT_MODELS=qwen,openai
CHAT_DEFAULT_MODEL=qwen
MODEL_QWEN_NAME=qwen-max
MODEL_QWEN_API_KEY=sk-xxx
MODEL_QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 存活探针，返回模型池与活跃会话数 |
| POST | `/chat` | 单轮补全，累加到指定会话 |
| POST | `/chat/stream` | 同上，以 SSE 增量返回 |
| GET | `/sessions/{session_id}` | 读取会话历史 |
| DELETE | `/sessions/{session_id}` | 销毁会话 |

### 请求体

```json
{
  "message": "string，1–8000 字符，必填",
  "session_id": "string，可选；缺省时服务端创建并返回新 ID",
  "model": "string，可选；模型别名，可在会话存续期内切换"
}
```

### 响应体 `POST /chat`

```json
{
  "session_id": "9f2c1a7b3e4d",
  "model": "qwen",
  "reply": "助手回复全文",
  "history_len": 5
}
```

### SSE 协议 `POST /chat/stream`

`Content-Type: text/event-stream`，四类事件：

| 事件 | 数据 | 时机 |
| --- | --- | --- |
| `meta` | `{"session_id","model"}` | 立即下发，客户端据此保存会话 ID |
| `delta` | `{"text":"增量片段"}` | 每个 token 块 |
| `error` | `{"message"}` | 上游异常，随后关闭连接 |
| `done` | `{"text_len","history_len"}` | 正常结束 |

```
event: meta
data: {"session_id":"9f2c1a7b3e4d","model":"qwen"}

event: delta
data: {"text":"你好"}

event: done
data: {"text_len":6,"history_len":5}
```

### 状态码

| 码 | 触发条件 |
| --- | --- |
| `400` | `model` 别名不在模型池中 |
| `404` | `session_id` 不存在或已被销毁 |
| `422` | 请求体校验失败（`message` 为空或超长） |
| `502` | 上游模型调用失败，`detail` 透传上游错误码 |

## 调用示例

```bash
BASE=http://127.0.0.1:8000

# 健康检查
curl -s $BASE/health

# 首轮：不传 session_id
curl -s -X POST $BASE/chat -H "Content-Type: application/json" \
  -d '{"message":"\u4f60\u597d","model":"qwen"}'

# 续聊：带上 session_id
curl -s -X POST $BASE/chat -H "Content-Type: application/json" \
  -d '{"message":"\u6211\u53eb\u4ec0\u4e48","session_id":"9f2c1a7b3e4d"}'

# 流式（-N 关闭缓冲）
curl -N -X POST $BASE/chat/stream -H "Content-Type: application/json" \
  -d '{"message":"\u5199\u4e00\u9996\u8bd7","session_id":"9f2c1a7b3e4d"}'

# 查看 / 销毁会话
curl -s $BASE/sessions/9f2c1a7b3e4d
curl -s -X DELETE $BASE/sessions/9f2c1a7b3e4d
```

> Windows Git Bash 下 `curl -d '{"message":"中文"}'` 会被控制台代码页转成非法 UTF-8，
> 服务端返回 `Error parsing the body`。用 `\uXXXX` 转义，或 `printf '...' > body.json` 后 `--data @body.json`。

## 工具调用图

`tool_loop.py` 是一个独立的命令行客户端，用 LangGraph 把「模型 → 工具 → 模型」的循环显式建图，
并靠 checkpointer 让同一会话跨轮累积上下文。不依赖 `app.py`，可单独运行。

```bash
.venv/Scripts/python.exe tool_loop.py          # 读 .env 里的 OLLAMA_* 
```

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 服务地址，跨机调用时改成对方 IP |
| `OLLAMA_MODEL` | `qwen3:4b` | 需具备工具调用能力的模型 |
| `TOOL_LOOP_SYSTEM_PROMPT` | 内置中文提示 | 每轮前置注入，不落库 |

图结构：

```
START → agent ──(有 tool_calls)──> tools ──┐
          ▲                                │
          └────────────────────────────────┘
          └──(无 tool_calls)──> END
```

- `agent` 节点复用同一个 `ChatOllama` 实例，调用前把工具 `bind_tools` 上去
- `tools` 节点是 `ToolNode`，按 `tool_calls` 自动分发并回填 `ToolMessage`
- `add_conditional_edges` 的判据是最后一条 `AIMessage` 是否带 `tool_calls`
- 多轮记忆：`MessagesState` + `add_messages` 增量合并，`MemorySaver` 按 `thread_id` 存档

内置工具 `get_weather(city)`、`add(a, b)` 为占位实现，接入真实 API 时替换函数体即可。

交互命令：`history` 查看当前上下文条数，`reset` 切换 `thread_id` 开新会话，`exit` 退出。

```
你：北京今天天气怎么样？
  [agent] 调用工具 get_weather{'city': '北京'}
  [tools] get_weather → 晴，3°C，西北风 2 级
助手：北京今天晴，3°C，西北风 2 级。

你：上海和成都呢？          # 省略主语的追问，依赖上一轮上下文
  [agent] 调用工具 get_weather{'city': '上海'}
  [agent] 调用工具 get_weather{'city': '成都'}
  [tools] get_weather → 多云，8°C
  [tools] get_weather → 小雨，12°C
助手：上海多云 8°C；成都小雨 12°C。
```

## 设计说明

**会话存储** —— `SessionStore` 为 `dict[session_id, Session]`，进程内内存结构；`Session.messages`
直接存放 LangChain 消息对象（`SystemMessage` / `HumanMessage` / `AIMessage`），无需二次序列化。
进程重启即清空，需要持久化时替换 `SessionStore` 内部实现即可，接口层不受影响。

**上下文裁剪** —— 保留首条 `system` 消息，从最早的历史开始丢弃，上限由
`CHAT_MAX_HISTORY_MESSAGES` 控制，防止长会话超出模型上下文窗口。

**并发控制** —— 每个会话独立 `asyncio.Lock`，同一会话的请求串行执行，避免并发写入把历史顺序打乱；
不同会话之间无锁竞争。全局会话表另有一把 `asyncio.Lock` 保护增删。

**错误语义** —— 上游调用失败时撤回本轮 `HumanMessage`；若会话是本次请求新建的，直接销毁，
不留下只有半截上下文的会话。SSE 场景下已发出的 `delta` 无法撤回，因此不写入历史，
统一以 `error` 事件告知客户端。

**模型实例** —— 启动时按别名各构建一个 `ChatOpenAI` 并复用，避免每请求重建连接池。

## 已知限制

- 会话不持久化，重启丢失；无跨进程共享，不支持多 worker 部署（`--workers > 1` 时各进程会话表独立）。
- `langchain-openai` 不解析第三方网关返回的 `reasoning_content` 等非标准字段，
  思考链内容不会出现在响应中；如上游支持，需改用厂商专用客户端或原生 SDK。
- 无鉴权层，默认面向本地或内网调试；公网暴露前需自行加 API Key 校验或反向代理。

## 项目结构

```
app.py            FastAPI 应用、会话存储、模型路由
test.py           OpenAI 兼容接口的命令行客户端（交互式 REPL + 流式打印）
tool_loop.py      LangGraph 工具调用图 + checkpointer 多轮记忆
.env.example      配置模板
pyproject.toml    依赖声明
uv.lock           依赖版本锁定
```
