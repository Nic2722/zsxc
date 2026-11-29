# FastAPI 多轮聊天接口（LangChain 版）

`app.py` 用 FastAPI 封装了一个多轮对话服务：模型调用走 LangChain 的 `ChatOpenAI`，
服务端按 `session_id` 维护会话历史，支持一次性 JSON 返回和 SSE 流式返回两种模式。

```
浏览器/客户端 ──POST /chat──▶ FastAPI ──▶ ChatOpenAI ──▶ 千问 / DeepSeek
                    ▲                        │
                    └── session_id ← 内存会话表(session_id → [System/Human/AI messages])
```

## 1. 环境准备

依赖已经装进 `.venv`（`fastapi`、`uvicorn[standard]`、`python-dotenv`、`langchain-openai`、`openai`）。
换新环境时重新安装：

```bash
uv pip install --python .venv/Scripts/python.exe -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "fastapi>=0.115" "uvicorn[standard]>=0.30" python-dotenv "langchain-openai>=1.8"
```

## 2. 配置密钥

密钥不放代码里，全部读 `.env`（已在 `.gitignore` 中）：

```bash
cp .env.example .env   # 然后填入自己的 API Key
```

| 变量 | 作用 |
| --- | --- |
| `CHAT_MODELS` | 逗号分隔的模型别名列表，别名会映射到下面的 `MODEL_<别名大写>_*` |
| `CHAT_DEFAULT_MODEL` | 不传 `model` 时使用的别名 |
| `MODEL_QWEN_NAME` / `_API_KEY` / `_BASE_URL` | 传给 `ChatOpenAI` 的 model / api_key / base_url |
| `MODEL_QWEN_TEMPERATURE` / `_TOP_P` / `_MAX_TOKENS` | 随机性与长度参数 |
| `MODEL_QWEN_ENABLE_THINKING` | 千问的思考开关，默认 `false` |
| `CHAT_SYSTEM_PROMPT` | 系统提示词 |
| `CHAT_MAX_HISTORY_MESSAGES` | 每个会话保留的对话轮数上限，默认 20 轮 |

## 3. 启动

```bash
PYTHONUTF8=1 .venv/Scripts/python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

交互式文档：<http://127.0.0.1:8000/docs>

> 用 `python -m uvicorn` 而不是 `.venv/Scripts/uvicorn.exe`；
> `PYTHONUTF8=1` 避免中文输出触发 GBK 编码报错。

## 4. 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 服务状态、可用模型、当前会话数 |
| POST | `/chat` | 非流式对话，返回完整回复 |
| POST | `/chat/stream` | 流式对话，返回 SSE |
| GET | `/sessions/{session_id}` | 查看某个会话的历史消息 |
| DELETE | `/sessions/{session_id}` | 删除会话（重置上下文） |

请求体三个字段：`message` 必填；`session_id` 留空则新建会话；`model` 可选别名。

### 关于中文参数

Git Bash 里 `curl -d '{"message":"你好"}'` 会被 Windows 代码页转成非法 UTF-8，服务端报
`Error parsing the body`。两种写法任选：

```bash
# 写法 A：用 Unicode 转义（推荐，命令行纯 ASCII）
-d '{"message":"\u4f60\u597d"}'

# 写法 B：body 写进文件
printf '{"message":"你好"}' > body.json && curl --data @body.json ...
```

## 5. curl 测试命令

```bash
# ① 健康检查
curl -s http://127.0.0.1:8000/health

# ② 第一轮：不传 session_id，服务端新建会话并返回
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"\u6211\u53eb\u5f20\u4e09\uff0c\u8bb0\u4f4f\u6211\u7684\u540d\u5b57","model":"qwen"}'
# → {"session_id":"a1b2c3d4e5f6","model":"qwen","reply":"...","history_len":3}

# ③ 第二轮：带上 session_id，模型能记住上一轮
SID=a1b2c3d4e5f6
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"\u6211\u53eb\u4ec0\u4e48\u540d\u5b57\uff1f\",\"session_id\":\"$SID\"}"

# ④ 流式对话（SSE，-N 关闭缓冲才能看到逐字输出）
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"\u5199\u4e00\u9996\u5173\u4e8e\u5927\u96fe\u7684\u8bd7\",\"session_id\":\"$SID\"}"

# ⑤ 查看会话历史
curl -s http://127.0.0.1:8000/sessions/$SID

# ⑥ 重置会话
curl -s -X DELETE http://127.0.0.1:8000/sessions/$SID

# ⑦ 错误分支
curl -s -o /dev/null -w "%{http_code}\n" -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" -d '{"message":"hi","session_id":"不存在"}'   # 404
curl -s -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"message":"hi","model":"xxx"}'                                              # 400 未知模型
curl -s -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"message":""}'                                                              # 422 校验失败
```

SSE 输出格式：

```
event: meta
data: {"session_id":"a1b2c3d4e5f6","model":"qwen"}

event: delta
data: {"text":"大"}

event: delta
data: {"text":"雾"}

event: done
data: {"text_len":128,"history_len":5}
```

前端按 `event:` 名分发即可：`meta` 拿会话号，`delta` 累加正文，`error` 提示失败，`done` 收尾。

## 6. 实现要点

- **多轮记忆**：`SessionStore` 是 `dict[session_id, Session]`，`Session.messages` 存 LangChain
  消息对象（`SystemMessage` / `HumanMessage` / `AIMessage`），超过 `CHAT_MAX_HISTORY_MESSAGES`
  轮自动裁剪最早的对话。
- **并发安全**：每个会话一把 `asyncio.Lock`，同一会话的请求串行执行，避免历史写乱。
- **失败不留脏数据**：调用失败时撤回本轮 `HumanMessage`（新建的会话直接删除），和 `test.py`
  里 `messages.pop()` 的行为一致。
- **异步调用**：用 `ainvoke` / `astream`，不会阻塞事件循环；`ChatOpenAI` 在启动时按别名各建一个实例复用。
- **思考过程**：`langchain_openai` 1.8 明确不提取第三方网关的 `reasoning_content`
  （见 `langchain_openai/chat_models/base.py` 顶部说明），所以流式响应只有正文。
  需要思考内容得换 provider 专用包或继续用原生 `openai` SDK。

## 7. 备注

- 会话表在内存里，服务重启即清空。要长期保存按课件第 5 章换 `RedisChatMessageHistory`。
- `test.py` 是原来的命令行版本，保留作对照，未改动。
- 千问 key 和 DeepSeek 代理 token 目前都已失效（401），接口逻辑本身已用假模型离线验证通过。
