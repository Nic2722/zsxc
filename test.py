import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DEEPSEEK_API_KEY = os.getenv("MODEL_DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("MODEL_DEEPSEEK_BASE_URL", "")
QWEN_API_KEY = os.getenv("MODEL_QWEN_API_KEY", "")
QWEN_BASE_URL = os.getenv("MODEL_QWEN_BASE_URL", "")
SYSTEM_PROMPT = os.getenv(
    "CHAT_SYSTEM_PROMPT",
    "你是一个严谨、直接的中文助手，回答简洁且给出可执行的细节。",
)

MODELS = {
    "1": {
        "name": "ca",
        "model": "gpt-6.2-astra",
        "api_key": DEEPSEEK_API_KEY,
        "base_url": DEEPSEEK_BASE_URL,
    },
    "2": {
        "name": "千问 Qwen4-Max",
        "model": "qwen4-max",
        "api_key": QWEN_API_KEY,
        "base_url": QWEN_BASE_URL,
    },
}


def build_client(config: dict[str, str]) -> OpenAI:
    kwargs: dict = {"api_key": config["api_key"], "timeout": 60.0, "max_retries": 2}
    if config["base_url"]:
        kwargs["base_url"] = config["base_url"]
    return OpenAI(**kwargs)


def chat_stream(
    client: OpenAI, config: dict[str, str], messages: list[dict[str, str]]
) -> str:
    request = {
        "model": config["model"],
        "messages": messages,
        "max_tokens": 2048,
        "stream": True,
    }
    if config["model"] == "qwen4-max":
        request["extra_body"] = {"enable_thinking": True}

    stream = client.chat.completions.create(**request)
    parts: list[str] = []
    showing_reasoning = False
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            if not showing_reasoning:
                print("思考过程：")
                showing_reasoning = True
            print(reasoning, end="", flush=True)
        content = delta.content
        if content:
            if not parts:
                if showing_reasoning:
                    print("\n")
                print("助手：", end="", flush=True)
            parts.append(content)
            print(content, end="", flush=True)
    print()
    return "".join(parts)


def main() -> None:
    print("请选择模型：")
    print("1. DeepSeek")
    print("2. 千问 Qwen4-Max")
    try:
        selection = input("输入 1 或 2：").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n已取消。")
        return

    config = MODELS.get(selection)
    if config is None:
        print("选择无效，请重新运行并输入 1 或 2。")
        return
    if not config["api_key"]:
        print(f"未配置 {config['name']} 的密钥，请在 .env 中填写对应的 *_API_KEY。")
        return

    client = build_client(config)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"已选择 {config['name']}，输入 exit 或 quit 结束对话。")

    while True:
        try:
            prompt = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n对话已结束。")
            break

        if prompt.lower() in {"exit", "quit"}:
            print("对话已结束。")
            break
        if not prompt:
            continue

        messages.append({"role": "user", "content": prompt})
        try:
            answer = chat_stream(client, config, messages)
            messages.append({"role": "assistant", "content": answer})
        except Exception as exc:
            messages.pop()
            print(f"调用失败：{exc}")


if __name__ == "__main__":
    main()