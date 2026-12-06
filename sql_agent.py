"""LangGraph SQL 查询工具：主 Agent 生成、校验、执行并根据结果重写 SQL。"""

from __future__ import annotations

import os

_NO_PROXY = ",".join(h for h in os.getenv("NO_PROXY", "").split(",") if ":" not in h)
os.environ["NO_PROXY"] = os.environ["no_proxy"] = _NO_PROXY or "localhost,127.0.0.1"

import re
import sqlite3
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

load_dotenv()


class Intent(BaseModel):
    allowed: bool = Field(description="是否为允许的只读数据查询")
    tables: list[str] = Field(description="查询涉及的表，只能从允许的表中选择")
    reason: str = Field(description="判断原因")


class SQLDraft(BaseModel):
    sql: str = Field(description="单条只读 SQL")
    explanation: str = Field(description="SQL 的作用和关联关系")


class State(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    tables: list[str]
    schema: str
    sql: str
    explanation: str
    columns: list[str]
    rows: list
    error: str
    attempts: int


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL,
            department_id INTEGER, salary REAL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, employee_id INTEGER,
            customer TEXT, amount REAL, status TEXT, created_at TEXT
        );
        INSERT INTO departments VALUES
            (1, '技术部'), (2, '销售部'), (3, '人事部');
        INSERT INTO employees VALUES
            (1, '张三', 1, 18000), (2, '李四', 1, 22000),
            (3, '王五', 2, 15000), (4, '赵六', 2, 16000),
            (5, '钱七', 3, 12000);
        INSERT INTO orders VALUES
            (1, 1, '甲公司', 5000, 'paid', '2026-11-01'),
            (2, 1, '乙公司', 8000, 'paid', '2026-11-02'),
            (3, 2, '丙公司', 12000, 'pending', '2026-11-03'),
            (4, 3, '丁公司', 6000, 'paid', '2026-11-04'),
            (5, 3, '戊公司', 3000, 'cancelled', '2026-11-05'),
            (6, 4, '己公司', 9000, 'paid', '2026-11-06');
    """)
    conn.execute("PRAGMA query_only = ON")

    def authorizer(action, arg1, arg2, db_name, trigger):
        if action in {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
                      sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_PRAGMA}:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)
    return conn


ALLOWED_TABLES = {"departments", "employees", "orders"}
MAX_ATTEMPTS = 2


def build_graph(model, conn: sqlite3.Connection):
    intent_chain = ChatPromptTemplate.from_messages([
        ("system", "你是 SQL 主 Agent。判断用户是否要求查询业务数据。允许表：departments、employees、orders。"
                   "增删改、建表、导出文件、无关问题一律拒绝；选择查询需要的表。"),
        MessagesPlaceholder(variable_name="messages"),
    ]) | model.with_structured_output(Intent)

    def check_intent(state: State) -> dict:
        intent = intent_chain.invoke({"messages": state["messages"]})
        if not intent.allowed:
            reason = intent.reason
            return {"messages": [model.invoke([
                SystemMessage(content="用一句中文礼貌拒绝，说明只支持只读数据查询。"),
                HumanMessage(content=reason),
            ])]}
        tables = [t for t in intent.tables if t in ALLOWED_TABLES]
        return {"tables": tables}

    def retrieve_schema(state: State) -> dict:
        tables = sorted(ALLOWED_TABLES)
        schema = "\n".join(
            f"{table}: " + ", ".join(
                f"{row[1]} {row[2]}" for row in conn.execute(f'PRAGMA table_info("{table}")')
            )
            for table in tables
        )
        print(f"\n[Schema 检索]\n{schema}")
        return {"tables": tables, "schema": schema}

    sql_chain = ChatPromptTemplate.from_messages([
        ("system", "你是 SQL 主 Agent。根据问题和 Schema 生成一条 SQLite 只读 SELECT SQL。"
                   "必要时使用 JOIN、GROUP BY、ORDER BY；只使用给出的表；最多返回 20 行；不要写多条语句。"),
        ("human", "问题：{question}\nSchema：\n{schema}"),
    ]) | model.with_structured_output(SQLDraft)

    def generate_sql(state: State) -> dict:
        draft = sql_chain.invoke(state)
        print(f"\n[SQL 生成] {draft.sql}\n说明：{draft.explanation}")
        return {"sql": draft.sql, "explanation": draft.explanation, "error": ""}

    def validate_sql(state: State) -> dict:
        sql = state["sql"].strip().rstrip(";")
        reason = ""
        if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
            reason = "只允许 SELECT 或 WITH 查询"
        elif ";" in sql:
            reason = "只允许一条 SQL 语句"
        elif re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b", sql, re.IGNORECASE):
            reason = "SQL 包含禁止的写操作"
        else:
            try:
                conn.execute("EXPLAIN QUERY PLAN " + sql).fetchmany(20)
            except sqlite3.Error as exc:
                reason = f"EXPLAIN 校验失败：{exc}"
        if reason:
            print(f"\n[多层校验失败] {reason}")
            return {"error": reason}
        print("\n[多层校验通过] 只读、单语句、EXPLAIN 检查通过")
        return {"error": ""}

    def execute_sql(state: State) -> dict:
        try:
            cursor = conn.execute(state["sql"])
            rows = cursor.fetchmany(21)
            return {"columns": [d[0] for d in cursor.description], "rows": rows[:20], "error": ""}
        except sqlite3.Error as exc:
            return {"columns": [], "rows": [], "error": f"执行失败：{exc}"}

    rewrite_chain = ChatPromptTemplate.from_messages([
        ("system", "你是 SQL 主 Agent。根据失败原因覆写 SQL，修正表名、字段、语法或查询条件。"
                   "如果失败原因是结果为空，必须保留用户原查询条件，不得擅自放宽或修改条件。"
                   "只输出一条 SQLite 只读 SELECT，最多 20 行。"),
        ("human", "原问题：{question}\nSchema：\n{schema}\n原 SQL：{sql}\n失败原因：{error}"),
    ]) | model.with_structured_output(SQLDraft)

    def rewrite_sql(state: State) -> dict:
        draft = rewrite_chain.invoke(state)
        print(f"\n[主 Agent 覆写] {draft.sql}\n原因：{state['error']}")
        return {"sql": draft.sql, "explanation": draft.explanation, "error": "",
                "attempts": state["attempts"] + 1}

    def inspect_result(state: State) -> dict:
        if not state["error"] and not state["rows"]:
            return {"error": "查询结果为空，请检查筛选条件是否过严"}
        return {}

    def check_result(state: State) -> str:
        if state["error"]:
            return "rewrite" if state["attempts"] < MAX_ATTEMPTS else "fail"
        if not state["rows"]:
            return "rewrite" if state["attempts"] < MAX_ATTEMPTS else "answer"
        return "answer"

    def fail(state: State) -> dict:
        return {"messages": [model.invoke([
            SystemMessage(content="用简洁中文告诉用户查询失败，并说明最后一条错误，不要编造结果。"),
            HumanMessage(content=state["error"]),
        ])]}

    answer_chain = ChatPromptTemplate.from_messages([
        ("system", "你是 SQL 主 Agent。根据查询结果用简洁中文回答用户，列出关键数据。"
                   "结果为空就明确说没有匹配记录，不要编造。"),
        ("human", "问题：{question}\nSQL：{sql}\n字段：{columns}\n结果：{rows}\n说明：{explanation}"),
    ])

    def natural_answer(state: State) -> dict:
        answer = model.invoke(answer_chain.invoke(state)).content
        print(f"\n[自然语言回答]\n{answer}")
        return {"messages": [AIMessage(content=answer)]}

    builder = StateGraph(State)
    builder.add_node("check_intent", check_intent)
    builder.add_node("retrieve_schema", retrieve_schema)
    builder.add_node("generate_sql", generate_sql)
    builder.add_node("validate_sql", validate_sql)
    builder.add_node("execute_sql", execute_sql)
    builder.add_node("check_result", inspect_result)
    builder.add_node("rewrite_sql", rewrite_sql)
    builder.add_node("fail", fail)
    builder.add_node("natural_answer", natural_answer)
    builder.add_edge(START, "check_intent")
    builder.add_conditional_edges("check_intent", lambda s: END if s["messages"][-1].type == "ai" else "retrieve_schema")
    builder.add_edge("retrieve_schema", "generate_sql")
    builder.add_edge("generate_sql", "validate_sql")
    builder.add_conditional_edges("validate_sql", lambda s: "execute_sql" if not s["error"] else "check_result")
    builder.add_edge("execute_sql", "check_result")
    builder.add_conditional_edges("check_result", check_result, {
        "rewrite": "rewrite_sql", "fail": "fail", "answer": "natural_answer",
    })
    builder.add_edge("rewrite_sql", "validate_sql")
    builder.add_edge("fail", END)
    builder.add_edge("natural_answer", END)
    return builder.compile()


def main() -> None:
    model = ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen3:4b"),
                       base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
                       temperature=0)
    conn = init_db()
    graph = build_graph(model, conn)
    print("示例：技术部工资最高的员工是谁？/ 每个部门的订单总额。输入 exit 退出。")
    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        try:
            graph.invoke({"messages": [HumanMessage(content=question)],
                          "question": question, "attempts": 0})
        except Exception as exc:
            print(f"调用失败：{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
