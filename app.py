"""用 FastAPI 封装的多轮聊天对话接口（LangChain ChatOpenAI + 内存会话表）。"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

ROLE_BY_TYPE = {"human": "user", "ai": "assistant", "system": "system"}


# --------------------------------------------------------------------------- #
# 模型配置
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelProfile:
    alias: str
    label: str
    model: str
    api_key: str
    base_url: str
    temperature: float = 1.0
    top_p: float = 0.9
    max_tokens: int = 2048
    enable_thinking: bool = False


def _read_env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def load_profiles() -> dict[str, ModelProfile]:
    profiles: dict[str, ModelProfile] = {}
    for alias in (item.strip() for item in _read_env("CHAT_MODELS").split(",")):
        if not alias:
            continue
        prefix = f"MODEL_{alias.upper()}_"
        api_key = _read_env(f"{prefix}API_KEY")
        if not api_key:
            raise RuntimeError(f"缺少环境变量 {prefix}API_KEY")
        profiles[alias] = ModelProfile(
            alias=alias,
            label=_read_env(f"{prefix}LABEL", alias),
            model=_read_env(f"{prefix}NAME", alias),
            api_key=api_key,
            base_url=_read_env(f"{prefix}BASE_URL"),
            temperature=float(_read_env(f"{prefix}TEMPERATURE", "1.0")),
            top_p=float(_read_env(f"{prefix}TOP_P", "0.9")),
            max_tokens=int(_read_env(f"{prefix}MAX_TOKENS", "2048")),
            enable_thinking=_read_env(f"{prefix}ENABLE_THINKING", "false").lower()
            in {"1", "true", "yes"},
        )
    if not profiles:
        raise RuntimeError(
            "未配置任何模型，请在 .env 中设置 CHAT_MODELS 及对应的 MODEL_* 变量"
        )
    return profiles


PROFILES: dict[str, ModelProfile] = load_profiles()
DEFAULT_MODEL = _read_env("CHAT_DEFAULT_MODEL", next(iter(PROFILES)))
SYSTEM_PROMPT = _read_env(
    "CHAT_SYSTEM_PROMPT",
    "你是一个严谨、直接的中文助手，回答简洁且给出可执行的细节。",
)
MAX_HISTORY_MESSAGES = int(_read_env("CHAT_MAX_HISTORY_MESSAGES", "20"))
REQUEST_TIMEOUT = float(_read_env("CHAT_TIMEOUT_SECONDS", "120"))


def build_chat_model(profile: ModelProfile) -> ChatOpenAI:
    kwargs: dict = {
        "model": profile.model,
        "api_key": profile.api_key,
        "temperature": profile.temperature,
        "top_p": profile.top_p,
        "max_tokens": profile.max_tokens,
        "timeout": REQUEST_TIMEOUT,
        "max_retries": 2,
    }
    if profile.base_url:
        kwargs["base_url"] = profile.base_url
    if profile.model.startswith("qwen"):
        kwargs["extra_body"] = {"enable_thinking": profile.enable_thinking}
    return ChatOpenAI(**kwargs)


CHAT_MODELS = {alias: build_chat_model(p) for alias, p in PROFILES.items()}


# --------------------------------------------------------------------------- #
# 会话表
# --------------------------------------------------------------------------- #
@dataclass
class Session:
    id: str
    model: str
    messages: list[BaseMessage] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    def __init__(self) -> None:
        self._items: dict[str, Session] = {}
        self._guard = asyncio.Lock()

    async def create(self, model: str) -> Session:
        async with self._guard:
            session = Session(id=uuid.uuid4().hex[:12], model=model)
            session.messages.append(SystemMessage(content=SYSTEM_PROMPT))
            self._items[session.id] = session
            return session

    async def get(self, session_id: str) -> Session:
        async with self._guard:
            session = self._items.get(session_id)
        if session is None:
            raise HTTPException(404, f"会话 {session_id} 不存在或已删除")
        return session

    async def delete(self, session_id: str) -> None:
        async with self._guard:
            if self._items.pop(session_id, None) is None:
                raise HTTPException(404, f"会话 {session_id} 不存在或已删除")

    async def list_ids(self) -> list[str]:
        async with self._guard:
            return list(self._items)

    def trim(self, session: Session) -> None:
        keep = MAX_HISTORY_MESSAGES * 2 + 1
        if len(session.messages) > keep:
            del session.messages[1 : len(session.messages) - keep + 1]


STORE = SessionStore()


# --------------------------------------------------------------------------- #
# 请求 / 响应模型
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000, description="用户输入")
    session_id: str | None = Field(
        default=None, description="留空则新建会话，服务端返回新的 session_id"
    )
    model: str | None = Field(
        default=None, description=f"模型别名，可选 {list(PROFILES)}，默认 {DEFAULT_MODEL}"
    )


class ChatResponse(BaseModel):
    session_id: str
    model: str
    reply: str
    history_len: int


class HistoryMessage(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    model: str
    created_at: float
    updated_at: float
    messages: list[HistoryMessage]


def resolve_model(request: ChatRequest | None, session: Session | None = None) -> str:
    alias = (request.model if request else None) or (
        session.model if session else None
    ) or DEFAULT_MODEL
    if alias not in CHAT_MODELS:
        raise HTTPException(400, f"未知模型 {alias}，可选：{list(PROFILES)}")
    return alias


def serialize(messages: list[BaseMessage]) -> list[HistoryMessage]:
    result = []
    for msg in messages:
        role = ROLE_BY_TYPE.get(msg.type, msg.type)
        content = msg.content
        if isinstance(content, list):
            content = "".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in content
            )
        result.append(HistoryMessage(role=role, content=str(content)))
    return result


def chunk_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
            if isinstance(part, (str, dict))
        )
    return ""


class UpstreamError(Exception):
    """屏蔽上游异常细节，只对外返回可展示的文本。"""


async def prepare(request: ChatRequest) -> tuple[Session, bool]:
    if request.session_id:
        session = await STORE.get(request.session_id)
        created = False
    else:
        session = await STORE.create(resolve_model(request))
        created = True
    if request.model:
        session.model = resolve_model(request, session)
    return session, created


async def complete(request: ChatRequest) -> tuple[Session, str]:
    session, created = await prepare(request)
    async with session.lock:
        session.messages.append(HumanMessage(content=request.message))
        try:
            res = await CHAT_MODELS[session.model].ainvoke(session.messages)
        except Exception as exc:
            if created:
                await STORE.delete(session.id)
            else:
                session.messages.pop()
            raise UpstreamError(str(exc)) from exc
        reply = chunk_text(res)
        session.messages.append(AIMessage(content=reply))
        session.updated_at = time.time()
        STORE.trim(session)
    return session, reply


# --------------------------------------------------------------------------- #
# 应用
# --------------------------------------------------------------------------- #
app = FastAPI(
    title="LangChain Chat API",
    description="FastAPI 封装的多轮对话接口，支持 JSON 与 SSE 流式两种返回。",
    version="1.0.0",
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "models": [{"alias": a, "label": p.label} for a, p in PROFILES.items()],
        "default_model": DEFAULT_MODEL,
        "sessions": len(await STORE.list_ids()),
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        session, reply = await complete(request)
    except UpstreamError as exc:
        raise HTTPException(502, f"模型调用失败：{exc}") from exc
    return ChatResponse(
        session_id=session.id,
        model=session.model,
        reply=reply,
        history_len=len(session.messages),
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    session, created = await prepare(request)

    async def generator() -> AsyncIterator[str]:
        def event(name: str, payload: dict) -> str:
            return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        yield event("meta", {"session_id": session.id, "model": session.model})
        buffer = ""
        failed = False
        async with session.lock:
            session.messages.append(HumanMessage(content=request.message))
            try:
                async for chunk in CHAT_MODELS[session.model].astream(
                    session.messages
                ):
                    text = chunk_text(chunk)
                    if text:
                        buffer += text
                        yield event("delta", {"text": text})
            except Exception as exc:
                failed = True
                yield event("error", {"message": f"模型调用失败：{exc}"})
            if failed:
                if created:
                    await STORE.delete(session.id)
                else:
                    session.messages.pop()
            else:
                session.messages.append(AIMessage(content=buffer))
                session.updated_at = time.time()
                STORE.trim(session)
        if not failed:
            yield event("done", {"text_len": len(buffer), "history_len": len(session.messages)})

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/sessions/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str) -> HistoryResponse:
    session = await STORE.get(session_id)
    return HistoryResponse(
        session_id=session.id,
        model=session.model,
        created_at=session.created_at,
        updated_at=session.updated_at,
        messages=serialize(session.messages),
    )


@app.delete("/sessions/{session_id}")
async def reset_session(session_id: str) -> dict:
    await STORE.delete(session_id)
    return {"deleted": session_id}
