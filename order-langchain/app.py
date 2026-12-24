"""LangChain order chat: DuckDB on MinIO Parquet + existing customer MCP."""

import asyncio
import json
import logging
import os
import re

from datetime import datetime
from zoneinfo import ZoneInfo
from urllib.parse import urlparse
from typing import Any

import duckdb
import sqlglot

from sqlglot import exp
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field
from langchain_core.callbacks import BaseCallbackHandler


# ======================================================
# Agent Debugging and Tool Execution Logging
# ======================================================

logger = logging.getLogger("order-chat")


class AgentDebugHandler(BaseCallbackHandler):

    def on_tool_start(
        self, serialized, input_str, **kwargs
    ):

        name = (serialized or {}).get("name", "unknown")

        logger.info(
            "[TOOL START] %s | input=%s",
            name,
            str(input_str)[:500]
        )

    def on_tool_end(self, output, **kwargs):

        logger.info(
            "[TOOL END] %s",
            str(output)[:500]
        )

    def on_tool_error(self, error, **kwargs):

        logger.error(
            "[TOOL ERROR] %s", error
        )


# ======================================================
# Environment Configuration
# ======================================================

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO")
)

log = logging.getLogger("order-chat")


S3_URL = os.getenv(
    "ORDERS_PARQUET_URI",
    "s3://warehouse/raw/stud01/*.parquet"
)

S3_ENDPOINT = os.getenv(
    "S3_ENDPOINT",
    "http://aistor-server.aistor-server.svc.cluster.local:9000"
)

MCP_URL = os.getenv(
    "CUSTOMER_MCP_URL",
    "http://customer-mcp:8000/mcp"
)

MODEL = os.getenv(
    "CHAT_MODEL",
    "gemma4:26b"
)

OLLAMA = os.getenv(
    "OLLAMA_BASE_URL",
    "http://ollama.default.svc.cluster.local:11434"
)

MAX_ROWS = min(
    int(os.getenv("MAX_ROWS", "100")),
    500
)

TZ = ZoneInfo("Asia/Seoul")


# Only the application administrator controls this S3 path.
# The LLM cannot modify it.

if not (
    S3_URL.startswith("s3://")
    or S3_URL.startswith("file://")
    or S3_URL.startswith("/")
):

    raise RuntimeError(
        "ORDERS_PARQUET_URI must be a trusted "
        "s3:// or local path"
    )


# ======================================================
# SQL String Escaping
# ======================================================

def sql_literal(value: str) -> str:

    return "'" + value.replace("'", "''") + "'"


# ======================================================
# DuckDB Connection and MinIO Configuration
# ======================================================

def db_connection():

    """
    Create a new DuckDB connection per request.
    No shared mutable connection is used.
    """

    con = duckdb.connect(database=":memory:")

    con.execute("INSTALL httpfs")

    con.execute("LOAD httpfs")


    # Disable TLS certificate verification only
    # in the training environment.

    con.execute(
        "SET enable_curl_server_cert_verification = false"
    )

    con.execute("SET TimeZone='Asia/Seoul'")


    if S3_URL.startswith("s3://"):

        u = urlparse(S3_ENDPOINT)

        if not u.hostname:

            raise RuntimeError(
                "S3_ENDPOINT invalid"
            )

        con.execute("INSTALL httpfs; LOAD httpfs;")


        # Create a temporary S3 secret.
        # Credentials are not persisted on disk.

        secret = f"""
        CREATE SECRET minio_secret (
            TYPE s3,
            PROVIDER config,

            KEY_ID {
                sql_literal(os.environ['S3_ACCESS_KEY'])
            },

            SECRET {
                sql_literal(os.environ['S3_SECRET_KEY'])
            },

            REGION 'us-east-1',

            ENDPOINT {
                sql_literal(u.netloc)
            },

            USE_SSL {
                'true' if u.scheme == 'https' else 'false'
            },

            URL_STYLE 'path'
        )
        """

        con.execute(secret)


    # Create a logical orders view over Parquet files.

    source = S3_URL.replace("file://", "")

    con.execute(
        f"""
        CREATE VIEW orders AS
        SELECT *
        FROM read_parquet(
            {sql_literal(source)},
            union_by_name=true
        )
        """
    )

    return con


# ======================================================
# SQL Validation and Security Restrictions
# ======================================================

BLOCKED_FUNCTIONS = {

    "read_parquet",
    "read_csv",
    "read_csv_auto",
    "read_json",
    "read_text",
    "read_blob",
    "sqlite_scan",
    "postgres_scan",
    "http_get",
    "query",
    "query_table",
    "current_setting"
}


def validate_sql(statement: str) -> str:

    try:

        trees = sqlglot.parse(
            statement,
            read="duckdb"
        )

    except Exception as e:

        raise ValueError(
            f"SQL parsing failed: {e}"
        ) from e


    # Allow only one SQL statement.

    if len(trees) != 1 or trees[0] is None:

        raise ValueError(
            "Only one SELECT statement is allowed."
        )


    tree = trees[0]


    # Allow only read-oriented queries.

    if not isinstance(
        tree,
        (exp.Select, exp.Union, exp.Subquery)
    ):

        raise ValueError(
            "Only SELECT or WITH ... SELECT "
            "statements are allowed."
        )


    # Block write operations and external connections.

    for node in tree.walk():

        if isinstance(
            node,
            (
                exp.Insert,
                exp.Update,
                exp.Delete,
                exp.Create,
                exp.Drop,
                exp.Alter,
                exp.Command,
                exp.Copy,
                exp.Attach,
                exp.Merge
            )
        ):

            raise ValueError(
                "Non-read-only SQL statements are prohibited."
            )


        if (
            isinstance(node, exp.Anonymous)
            and node.name.lower() in BLOCKED_FUNCTIONS
        ):

            raise ValueError(
                f"Prohibited function: {node.name}"
            )


    # Allow CTE aliases, but physical tables
    # may only reference the orders relation.

    ctes = {
        c.alias.lower()
        for c in tree.find_all(exp.CTE)
    }


    for table in tree.find_all(exp.Table):

        if (
            table.db
            or table.catalog
            or table.name.lower()
            not in ({"orders"} | ctes)
        ):

            raise ValueError(
                f"Table not allowed: {table.sql()}"
            )


    if not list(tree.find_all(exp.Table)):

        raise ValueError(
            "The query must reference the orders table."
        )


    return tree.sql(dialect="duckdb")


# ======================================================
# Tool 1: Retrieve Order Data Schema
# ======================================================

@tool
def get_order_schema() -> str:

    """
    Return the exact column names and data types
    of the orders Parquet dataset.

    Call this tool before generating SQL.
    """

    con = db_connection()

    try:

        rows = con.execute(
            "DESCRIBE orders"
        ).fetchall()

        return json.dumps(
            [
                {
                    "column": r[0],
                    "type": r[1]
                }
                for r in rows
            ],
            ensure_ascii=False
        )

    finally:

        con.close()


# ======================================================
# Tool 2: Execute Order Analysis SQL
# ======================================================

@tool
def query_orders(sql: str) -> str:

    """
    Execute one read-only DuckDB SELECT statement
    against the orders Parquet dataset.

    The SQL table name must be orders.
    The number of returned rows is limited.
    """

    safe = validate_sql(sql)

    con = db_connection()

    try:

        # Enforce the maximum number of result rows
        # regardless of the original SQL LIMIT.

        cur = con.execute(
            f"""
            SELECT *
            FROM ({safe}) AS result
            LIMIT {MAX_ROWS + 1}
            """
        )

        columns = [
            d[0] for d in cur.description
        ]

        data = cur.fetchall()

        truncated = len(data) > MAX_ROWS


        out = [

            dict(
                zip(
                    columns,

                    (
                        str(v)
                        if isinstance(v, (datetime, bytes))
                        else v

                        for v in row
                    )
                )
            )

            for row in data[:MAX_ROWS]
        ]


        return json.dumps(
            {
                "rows": out,
                "returned": len(out),
                "truncated": truncated
            },
            ensure_ascii=False,
            default=str
        )


    except Exception as e:

        return json.dumps(
            {"error": str(e)},
            ensure_ascii=False
        )


    finally:

        con.close()


# ======================================================
# Discover Available MCP Tools
# ======================================================

async def mcp_tools():

    async with streamable_http_client(
        MCP_URL
    ) as (reader, writer, *_):

        async with ClientSession(
            reader,
            writer
        ) as session:

            await session.initialize()

            result = await session.list_tools()

            return [

                {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": t.input_schema
                }

                for t in result.tools
            ]


# ======================================================
# Execute MCP Tool Calls
# ======================================================

async def mcp_call(
    tool_name: str,
    arguments: dict
):

    async with streamable_http_client(
        MCP_URL
    ) as (reader, writer, *_):

        async with ClientSession(
            reader,
            writer
        ) as session:

            await session.initialize()

            result = await session.call_tool(
                name=tool_name,
                arguments=arguments
            )

            return result.model_dump()


# ======================================================
# MCP Tool Discovery Wrapper
# ======================================================

@tool
def discover_customer_tools() -> str:

    """
    Discover customer MCP tools and their
    JSON schemas before calling customer MCP.
    """

    return json.dumps(

        asyncio.run(mcp_tools()),

        ensure_ascii=False,

        default=str
    )


# ======================================================
# Generic MCP Tool Invocation
# ======================================================

@tool
def call_customer_mcp(
    tool_name: str,
    arguments_json: dict[str, Any] | str
) -> str:

    """
    Call a customer MCP tool.

    Args:
        tool_name: Name of the MCP tool to call.
        arguments_json: MCP tool arguments
                        (JSON object or string).
    """

    try:

        # Parse JSON only when the argument is a string.

        if isinstance(arguments_json, str):

            arguments = json.loads(
                arguments_json
            )

        else:

            arguments = arguments_json


        if not isinstance(arguments, dict):

            raise ValueError(
                "arguments_json must be a JSON object."
            )


        result = asyncio.run(

            mcp_call(
                tool_name,
                arguments
            )
        )


        return json.dumps(
            result,
            ensure_ascii=False,
            default=str
        )


    except Exception as e:

        log.exception(
            "Customer MCP call failed"
        )

        return json.dumps(
            {"error": str(e)},
            ensure_ascii=False
        )


# ======================================================
# Tool 3: Retrieve Customer Information by ID
# ======================================================

@tool
def get_customer_info(customer_id: str) -> str:

    """
    Retrieve the customer name, grade, region,
    and address by customer ID.

    Args:
        customer_id: Customer ID to look up,
                     for example, C001.
    """

    try:

        result = asyncio.run(

            mcp_call(
                "get_customer_info",

                {
                    "customer_id": customer_id
                }
            )
        )


        return json.dumps(

            result,

            ensure_ascii=False,

            default=str
        )


    except Exception as e:

        log.exception(
            "Customer MCP lookup failed"
        )

        return json.dumps(
            {"error": str(e)},
            ensure_ascii=False
        )


# ======================================================
# Tool 4: Search Customers by Name
# ======================================================

@tool
def search_customer(customer_name: str) -> str:

    """
    Search for customers by customer name.

    Return customer ID, customer name,
    grade, region, and address.

    Use this tool when only the customer name
    is provided and the customer ID is unknown.
    """

    try:

        result = asyncio.run(

            mcp_call(
                "search_customer",

                {
                    "customer_name": customer_name
                }
            )
        )


        return json.dumps(

            result,

            ensure_ascii=False,

            default=str
        )


    except Exception as e:

        log.exception(
            "Customer search failed"
        )

        return json.dumps(
            {"error": str(e)},
            ensure_ascii=False
        )


# ======================================================
# Tool 5: Retrieve Current Date and Time
# ======================================================

@tool
def current_korean_date() -> str:

    """
    Get the current date and time in Asia/Seoul
    for today, yesterday, and date-range filters.
    """

    return datetime.now(TZ).isoformat(
        timespec="seconds"
    )


# ======================================================
# LLM System Prompt
# ======================================================

SYSTEM = """
You are an order and customer data analysis agent.
Respond in English.

Rules:

1. Do not guess aggregated values or calculations.
   Always base your answers on actual tool results.

2. Before executing the first order query,
   call get_order_schema to identify the actual columns.

   In DuckDB SQL, query only the orders table.

3. Always retrieve customer names, grades,
   addresses, and regions using
   get_customer_info(customer_id).

   This tool calls the Customer MCP Server internally.

   Do not invent or call nonexistent tools such as
   get_customer_details.

   Obtain customer_id from the order data and
   pass it to get_customer_info.

4. For compound questions, follow this sequence:

   - Aggregate the required order data.
   - Obtain the customer ID.
   - Retrieve customer details.
   - Query additional order data using the same ID.

5. For references such as "that customer",
   find the corresponding customer_id from
   previous messages or results.

   Ask for clarification if the customer is ambiguous.

6. For "today" and "yesterday",
   use the current_korean_date tool.

   Apply date filters from midnight in Asia/Seoul
   up to, but excluding, the next midnight.

   Assume operationally that order_time is stored
   in Korean local time.

7. "Ordered the most" means the sum of quantity.

   "Highest order value" means the sum of total_amount.

   If multiple customers or products share first place,
   report all tied results.

8. If the MCP response does not contain an address,
   do not invent one.

   Respond with "No address information available".

9. Do not fabricate facts that are absent
   from the retrieved data.

   Distinguish empty results from failed queries.

   Briefly state the date filters and ranking criteria
   used in the analysis.

10. Customer personal information should only be
    provided to authorized users.

    This demonstration does not include separate
    authentication functionality.

    Use it only in a protected environment.
"""


# ======================================================
# Initialize Ollama LLM
# ======================================================

llm = ChatOllama(

    model=MODEL,

    base_url=OLLAMA,

    temperature=0,

    num_predict=int(
        os.getenv("NUM_PREDICT", "2048")
    ),

    client_kwargs={
        "timeout": float(
            os.getenv("OLLAMA_TIMEOUT", "180")
        )
    }
)


# ======================================================
# Create LangChain Agent
# ======================================================

agent = create_agent(

    model=llm,

    tools=[
        get_order_schema,
        query_orders,
        get_customer_info,
        search_customer,
        current_korean_date
    ],

    system_prompt=SYSTEM,

    checkpointer=InMemorySaver()
)


# ======================================================
# FastAPI Application
# ======================================================

app = FastAPI(
    title="Order Chat: LangChain + MinIO + Customer MCP"
)


# ======================================================
# Chat Request Model
# ======================================================

class ChatInput(BaseModel):

    session_id: str = Field(
        default="demo",
        min_length=1,
        max_length=128
    )

    message: str = Field(
        min_length=1,
        max_length=3000
    )


# ======================================================
# Health Check Endpoint
# ======================================================

@app.get("/health")
def health():

    return {

        "status": "ok",

        "model": MODEL,

        "parquet": S3_URL,

        "mcp": MCP_URL,

        "note": (
            "Connectivity is not checked by this endpoint"
        )
    }


# ======================================================
# Chat API Endpoint
# ======================================================

@app.post("/chat")
def chat(body: ChatInput):

    try:

        # Execute the LangChain agent.

        result = agent.invoke(

            {
                "messages": [

                    HumanMessage(
                        content=body.message
                    )
                ]
            },

            config={

                "configurable": {

                    "thread_id": body.session_id
                },

                "recursion_limit": 40,

                "callbacks": [
                    AgentDebugHandler()
                ]
            }
        )


        # Extract the final AI response.

        answer = result["messages"][-1].content


        if not isinstance(answer, str):

            answer = json.dumps(
                answer,
                ensure_ascii=False
            )


        return {

            "session_id": body.session_id,

            "answer": answer
        }


    except Exception as e:

        log.exception("Agent error")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ======================================================
# Web User Interface
# ======================================================

HTML = '''
<!doctype html>
<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
      content="width=device-width,initial-scale=1">

<title>Order Chat</title>

<style>

body {
    font-family: system-ui, sans-serif;
    max-width: 800px;
    margin: 35px auto;
    padding: 0 18px;
}

#messages {
    height: 65vh;
    overflow: auto;
    border: 1px solid #ccc;
    padding: 16px;
    white-space: pre-wrap;
    border-radius: 8px;
}

.msg {
    margin: 12px 0;
}

.me {
    color: #1257a3;
}

.bot {
    color: #125d44;
}

form {
    display: flex;
    margin-top: 12px;
    gap: 8px;
}

input {
    flex: 1;
    padding: 12px;
}

button {
    padding: 10px 18px;
}

</style>

</head>

<body>

<h2>Order Chat · LangChain</h2>

<p>MinIO Parquet + Customer MCP</p>

<div id="messages"></div>

<form id="f">

    <input
        id="q"
        placeholder="Ask about order information"
        required
    >

    <button id="send">Ask</button>

</form>


<script>

// Create a unique session ID.

const sid = crypto.randomUUID();

const el = document.querySelector('#messages');


// Handle user question submission.

document.querySelector('#f').onsubmit = async (e) => {

    e.preventDefault();

    const q = document.querySelector('#q');

    const text = q.value.trim();

    if (!text) return;

    q.value = '';


    add('User', text, 'me');

    add('AI', 'Retrieving data...', 'bot');


    const last = el.lastElementChild;

    document.querySelector('#send').disabled = true;


    try {

        // Send the question to the FastAPI endpoint.

        const r = await fetch('/chat', {

            method: 'POST',

            headers: {
                'Content-Type': 'application/json'
            },

            body: JSON.stringify({

                session_id: sid,

                message: text
            })
        });


        const x = await r.json();


        // Display the AI response.

        last.textContent = 'AI: ' + (

            r.ok
                ? x.answer
                : JSON.stringify(x)
        );


    } catch (err) {

        last.textContent = 'AI error: ' + err;


    } finally {

        document.querySelector('#send')
            .disabled = false;
    }
};


// Append a chat message to the web interface.

function add(name, msg, cls) {

    const p = document.createElement('div');

    p.className = 'msg ' + cls;

    p.textContent = name + ': ' + msg;

    el.appendChild(p);

    el.scrollTop = el.scrollHeight;
}

</script>

</body>

</html>
'''


# ======================================================
# Serve the Web Interface
# ======================================================

@app.get("/", response_class=HTMLResponse)
def home():

    return HTML