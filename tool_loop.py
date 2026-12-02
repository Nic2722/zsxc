"""LangGraph 版 tool_loop：agent 与 tools 节点循环，checkpointer 提供多轮记忆。

对照 20261201/test1-3.py 里手写的 `while True` + `run_tool` 分支：
循环控制交给图的条件边，工具分发交给 ToolNode，历史累积交给 add_messages。
"""

from __future__ import annotations

import os

# 代理软件注入的 NO_PROXY 含裸 IPv6 字面量（[::1],::1），httpx 0.28/0.29 解析会抛
# InvalidURL，必须在导入任何 httpx 依赖之前剔除，否则连 Client 都建不出来。
_NO_PROXY = ",".join(
    host for host in os.environ.get("NO_PROXY", "").split(",") if ":" not in host
) or "localhost,127.0.0.1"
os.environ["NO_PROXY"] = os.environ["no_proxy"] = _NO_PROXY

from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
SYSTEM_PROMPT = os.getenv(
    "TOOL_LOOP_SYSTEM_PROMPT",
    "你是一个可以使用工具的助手。需要外部信息或计算时先调用工具，拿到结果后再回答用户。",
)


# --------------------------------------------------------------------------- #
# 1. 状态：messages 以 add_messages 追加，而不是整体覆盖
# --------------------------------------------------------------------------- #
class State(TypedDict):
    messages: Annotated[list, add_messages]


# --------------------------------------------------------------------------- #
# 2. 工具：@tool 的 docstring 与类型注解即 schema，无需再手写 run_tool 分支
# --------------------------------------------------------------------------- #
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。"""
    table = {"北京": "晴，3°C，西北风 2 级", "上海": "多云，8°C", "成都": "小雨，12°C"}
    return table.get(city, f"{city}：暂无天气数据")


@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和。"""
    return a + b


TOOLS = [get_weather, add]


# --------------------------------------------------------------------------- #
# 3. 模型：bind_tools 后由模型自己产出 tool_calls，不再用 JSON 提示词模拟
# --------------------------------------------------------------------------- #
llm_with_tools = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
).bind_tools(TOOLS)


def call_model(state: State) -> dict:
    """系统提示词只在前置位注入，不写入持久化的会话历史。"""
    messages = state["messages"]
    if not messages or messages[0].type != "system":
        messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]
    return {"messages": [llm_with_tools.invoke(messages)]}


def route(state: State) -> str:
    """条件边：最后一条 AIMessage 带 tool_calls 就去工具节点，否则收尾。"""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


# --------------------------------------------------------------------------- #
# 4. 建图：agent → (tools ⇄ agent)* → END
# --------------------------------------------------------------------------- #
builder = StateGraph(State)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------- #
# 5. 运行：把每一轮的新消息按节点打印出来，便于观察循环
# --------------------------------------------------------------------------- #
def render(node: str, message) -> None:
    if isinstance(message, ToolMessage):
        print(f"  [{node}] {message.name or message.tool_call_id} → {message.content}")
    elif isinstance(message, AIMessage) and message.tool_calls:
        for call in message.tool_calls:
            print(f"  [{node}] 调用工具 {call['name']}{call['args']}")
    elif isinstance(message, AIMessage) and message.content:
        print(f"助手：{message.content}")


def run_turn(config: dict, text: str) -> None:
    for chunk in graph.stream(
        {"messages": [HumanMessage(content=text)]}, config, stream_mode="updates"
    ):
        for node, update in chunk.items():
            for message in update.get("messages", []):
                render(node, message)


def main() -> None:
    thread_id = input("会话 ID（回车用 default，换 ID 即开新会话）：").strip() or "default"
    config = {"configurable": {"thread_id": thread_id}}
    print(f"模型 {OLLAMA_MODEL} @ {OLLAMA_BASE_URL} | thread={thread_id}")
    print("输入 exit / quit 退出，reset 换新会话，history 查看上下文条数。")

    while True:
        try:
            text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if text.lower() in {"exit", "quit"}:
            print("已退出。")
            break
        if not text:
            continue
        if text.lower() == "history":
            snapshot = graph.get_state(config)
            print(f"上下文 {len(snapshot.values.get('messages', []))} 条消息")
            continue
        if text.lower() == "reset":
            thread_id = input("新的会话 ID：").strip() or f"default-{os.getpid()}"
            config = {"configurable": {"thread_id": thread_id}}
            print(f"已切换到 thread={thread_id}")
            continue

        try:
            run_turn(config, text)
        except Exception as exc:
            print(f"调用失败：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
