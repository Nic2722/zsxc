import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


load_dotenv()


@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(char not in allowed for char in expression):
        raise ValueError("表达式只允许数字和 + - * / 括号")
    return str(eval(expression, {"__builtins__": {}}, {}))


def build_agent(model):
    # 从 Agent 有独立对话，只能使用具体工具，不能继续派发任务。
    worker = create_agent(
        model=model,
        tools=[get_weather, calculate],
        system_prompt=(
            "你是从智能体，只完成 prompt 明确要求的一项任务，不扩展任务，不再派发任务。"
            "需要查天气就只查天气，需要计算就只计算，最后用简短中文返回结果。"
        ),
    )

    @tool
    def task(prompt: str) -> str:
        """把一项自包含的子任务交给从智能体，返回它的最终结果。"""
        result = worker.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"recursion_limit": 20},
        )
        for message in reversed(result["messages"]):
            if message.type == "ai" and not message.tool_calls:
                return str(message.content)
        return "从智能体没有返回结果"

    # 主 Agent 自己不带业务工具，只能通过 task 调度从 Agent。
    return create_agent(
        model=model,
        tools=[task],
        system_prompt=(
            "你是主智能体，只负责任务规划和汇总，不直接查天气或计算。"
            "复杂任务先拆成独立子任务，再逐个调用 task，每次只分配一个动作。"
            "后续任务的 prompt 必须自包含，并把前一项结果中需要的数据写进去。"
            "例如先查天气，拿到气温后必须再调用 task 让从智能体计算，不能自己计算。"
            "收到子任务结果后，根据结果调整下一步；信息足够后用中文汇总最终答案。"
        ),
    )


if __name__ == "__main__":
    model = ChatOpenAI(
        model=os.getenv("QWEN_MODEL", "qwen4-max"),
        api_key=os.environ["MODEL_QWEN_API_KEY"],
        base_url=os.environ["MODEL_QWEN_BASE_URL"],
        temperature=0,
        extra_body={"enable_thinking": False},
    )
    agent = build_agent(model)
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    print(f"用户：{question}\n")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 30},
    )
    print(result["messages"][-1].content)
