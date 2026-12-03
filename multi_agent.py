"""多 Agent 主从模式：主 Agent 规划、子 Agent 并行执行、主 Agent 汇总。"""

from __future__ import annotations

import os

_NO_PROXY = ",".join(h for h in os.getenv("NO_PROXY", "").split(",") if ":" not in h)
os.environ["NO_PROXY"] = os.environ["no_proxy"] = _NO_PROXY or "localhost,127.0.0.1"

from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send
from pydantic import BaseModel, Field

load_dotenv()


class TravelPlan(BaseModel):
    city: str = Field(description="目的地城市")
    days: int = Field(description="旅行天数，默认 1")
    travelers: int = Field(description="出行人数，默认 1")
    agents: list[Literal["weather", "scenic", "food", "budget"]] = Field(description="需要调用的子 Agent")


class State(TypedDict):
    messages: Annotated[list, add_messages]
    plan: dict


class WorkerInput(TypedDict):
    plan: dict
    kind: str


@tool
def get_weather(city: str) -> str:
    """查询城市天气。"""
    return {"北京": "晴，3~12°C，西北风 3 级", "上海": "多云，8~16°C",
            "成都": "阴，10~18°C", "杭州": "晴，9~19°C"}.get(city, "暂无天气数据")


@tool
def search_scenic(city: str) -> str:
    """查询城市景点。"""
    return {"北京": "故宫（需预约、周一闭馆）、天坛、颐和园、八达岭长城",
            "上海": "外滩、豫园、陆家嘴", "成都": "大熊猫基地、宽窄巷子、都江堰",
            "杭州": "西湖、灵隐寺、西溪湿地"}.get(city, "暂无景点数据")


@tool
def search_food(city: str) -> str:
    """查询城市美食。"""
    return {"北京": "北京烤鸭、炸酱面、卤煮", "上海": "生煎包、小笼包、葱油拌面",
            "成都": "火锅、担担面、钟水饺", "杭州": "西湖醋鱼、片儿川、东坡肉"}.get(city, "暂无美食数据")


@tool
def calculate_budget(city: str, days: int, travelers: int) -> str:
    """估算住宿、餐饮、门票和市内交通预算，不含往返大交通。"""
    daily = {"北京": 450, "上海": 550, "成都": 350, "杭州": 420}.get(city, 400)
    return f"{city}{days}天{travelers}人：{daily} 元/人/天，合计 {daily * days * travelers} 元，不含往返大交通"


WORKERS = {
    "weather": ("天气顾问", get_weather, "根据天气结果给出穿衣和出行建议。"),
    "scenic": ("景点规划师", search_scenic, "根据景点结果按天数安排路线，并提醒预约信息。"),
    "food": ("美食顾问", search_food, "根据美食结果推荐特色菜品。"),
    "budget": ("预算专员", calculate_budget, "根据预算结果说明费用范围和不包含的项目。"),
}


def build_worker(model, kind: str):
    role, tool_func, instruction = WORKERS[kind]

    def work(state: WorkerInput) -> dict:
        plan = TravelPlan(**state["plan"])
        args = {name: getattr(plan, name) for name in tool_func.args}
        data = tool_func.invoke(args)
        answer = model.invoke([
            SystemMessage(content=f"你是{role}。{instruction}只依据工具结果回答，简洁输出中文，不要编造数据。"),
            HumanMessage(content=f"旅行计划：{plan.model_dump_json()}\n工具结果：{data}"),
        ])
        print(f"\n[{role}]\n{answer.content}")
        return {"messages": [HumanMessage(content=answer.content, name=f"{kind}_agent")]}

    return work


def build_graph(model):
    planner = ChatPromptTemplate.from_messages([
        ("system", "你是旅行主 Agent。从用户最新需求中提取城市、天数、人数，选择需要调用的子 Agent。"
                   "默认 1 天 1 人；追问时结合历史理解。至少选择一个子 Agent，涉及费用或人数变化时必须调用 budget。"
                   "不要编造缺失的城市。"),
        MessagesPlaceholder(variable_name="messages"),
    ]) | model.with_structured_output(TravelPlan)

    def supervise(state: State) -> dict:
        plan = planner.invoke({"messages": state["messages"]})
        print(f"\n[主 Agent] {plan.city}{plan.days}天，调用：{', '.join(plan.agents)}")
        return {"plan": plan.model_dump()}

    def dispatch(state: State) -> list[Send]:
        return [Send(f"{kind}_agent", {"plan": state["plan"], "kind": kind})
                for kind in state["plan"]["agents"]]

    def summarize(state: State) -> dict:
        answer = model.invoke([
            SystemMessage(content="你是主 Agent。汇总本轮子 Agent 的报告，按天气、行程、美食、预算分节输出，"
                                 "只保留相关部分，不添加报告之外的事实。"),
            *state["messages"],
        ])
        return {"messages": [answer]}

    builder = StateGraph(State)
    builder.add_node("supervisor", supervise)
    builder.add_node("summarize", summarize)
    for kind in WORKERS:
        builder.add_node(f"{kind}_agent", build_worker(model, kind))
        builder.add_edge(f"{kind}_agent", "summarize")

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", dispatch)
    builder.add_edge("summarize", END)
    return builder.compile(checkpointer=MemorySaver())


def main() -> None:
    model = ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen3:4b"),
                       base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
                       temperature=0)
    graph = build_graph(model)
    config = {"configurable": {"thread_id": input("会话 ID（回车用 default）：").strip() or "default"}}
    print("示例：帮我规划北京 3 天 2 人的旅行，注意天气和预算。输入 exit 退出。")
    while True:
        try:
            text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        try:
            for chunk in graph.stream({"messages": [HumanMessage(content=text)]},
                                      config, stream_mode="updates"):
                if "summarize" in chunk:
                    print(f"\n[主 Agent 汇总]\n{chunk['summarize']['messages'][-1].content}")
        except Exception as exc:
            print(f"调用失败：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
