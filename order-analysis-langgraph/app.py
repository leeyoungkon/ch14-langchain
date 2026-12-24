"""LangChain Order Chat with Sales Trend Analysis,
DuckDB, MinIO Parquet, Customer MCP, and Voice Interface.
"""

import asyncio
import json
import logging
import os
import re

from contextlib import closing
from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo
from urllib.parse import urlparse
from typing import Any, TypedDict

import duckdb
import sqlglot

from sqlglot import exp
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field


# ======================================================
# Agent Debug Handler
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
            "[TOOL ERROR] %s",
            error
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
    "s3://warehouse/raw/stud01/**/*.parquet"
)

S3_ENDPOINT = os.getenv(
    "S3_ENDPOINT",
    "https://aistor-server.aistor-server.svc.cluster.local:443"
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


# Only the application administrator controls the S3 path.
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
# DuckDB Connection
# ======================================================

def db_connection():

    """
    Create a new DuckDB connection for each request.
    No shared mutable connection is used.
    """

    con = duckdb.connect(
        database=":memory:"
    )

    con.execute(
        "SET TimeZone='Asia/Seoul'"
    )

    if S3_URL.startswith("s3://"):

        u = urlparse(S3_ENDPOINT)

        if not u.hostname:

            raise RuntimeError(
                "Invalid S3_ENDPOINT"
            )

        con.execute(
            "INSTALL httpfs; LOAD httpfs;"
        )

        verify_cert = (

            os.getenv(
                "S3_VERIFY_SSL",
                "false"
            ).lower() != "false"
        )

        con.execute(
            "SET enable_curl_server_cert_verification = "
            + str(verify_cert).lower()
        )


        # Create a temporary S3 secret.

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
# SQL Validation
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


    if len(trees) != 1 or trees[0] is None:

        raise ValueError(
            "Only one SELECT statement is allowed."
        )


    tree = trees[0]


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


    # Allow CTE aliases and the orders table only.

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
# Tool 1: Retrieve Order Schema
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
# Tool 2: Query Order Data
# ======================================================

@tool
def query_orders(sql: str) -> str:

    """
    Execute a read-only DuckDB SELECT statement
    against the orders Parquet dataset.

    Use orders as the SQL table name.
    The number of returned rows is limited.
    """

    safe = validate_sql(sql)

    con = db_connection()

    try:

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
# MCP Tool Discovery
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
# MCP Tool Invocation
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
# Discover Customer MCP Tools
# ======================================================

@tool
def discover_customer_tools() -> str:

    """
    Discover available customer MCP tools
    and their JSON schemas.
    """

    return json.dumps(

        asyncio.run(mcp_tools()),

        ensure_ascii=False,

        default=str
    )


# ======================================================
# Generic Customer MCP Tool
# ======================================================

@tool
def call_customer_mcp(

    tool_name: str,

    arguments_json: dict[str, Any] | str

) -> str:

    """
    Call a customer MCP tool.

    Args:
        tool_name: Name of the MCP tool.
        arguments_json: Tool arguments as a JSON
                        object or JSON string.
    """

    try:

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
# Tool 3: Retrieve Customer Information
# ======================================================

@tool
def get_customer_info(customer_id: str) -> str:

    """
    Retrieve customer name, grade, region,
    and address using a customer ID.

    Args:
        customer_id: Customer ID, e.g., C001.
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
    Search for customers by name.

    Return customer ID, name, grade, region,
    and address.

    Use this tool when the customer ID is unknown.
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
# Agent System Prompt
# ======================================================

SYSTEM = """
You are an order and customer data analysis agent.
Respond in English.

Rules:

1. Never guess aggregated values or calculations.
   Always use actual tool results.

2. Before querying order data, call get_order_schema
   to identify the available columns.
   Use only the orders table in DuckDB SQL.

3. Retrieve customer names, grades, addresses,
   and regions using get_customer_info(customer_id).

   This tool internally calls the Customer MCP Server.

   Do not invent nonexistent tools such as
   get_customer_details.

   Obtain customer_id from order data before
   calling get_customer_info.

4. For compound questions, follow this sequence:

   Order aggregation
   → Customer ID retrieval
   → Customer information lookup
   → Additional order queries using the same ID.

5. For references such as "that customer",
   identify the customer ID from previous
   conversation messages or tool results.
   Ask for clarification if necessary.

6. For "today" and "yesterday", use
   current_korean_date and apply date filters
   from midnight to the next midnight in Asia/Seoul.

   Assume order_time is stored in Korean local time.

7. "Ordered the most" means SUM(quantity).

   "Highest order value" means SUM(total_amount).

   Report ties if multiple entities share first place.

8. Do not invent customer addresses.
   If the address is unavailable, respond with
   "No address information available".

9. Do not fabricate facts that are absent from
   the retrieved data.

   Distinguish empty results from failed queries.

   Briefly state the date filters and ranking
   criteria used.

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
# Sales Trend SQL
# ======================================================

# This workflow uses fixed parameterized SQL queries
# against the trusted orders view.

SALES_SQL = """
    SELECT
        time_bucket(
            CAST(? AS INTERVAL),
            CAST(order_time AS TIMESTAMP)
        ) AS bucket,

        SUM(total_amount) AS sales,

        COUNT(*) AS order_rows,

        MAX(
            CAST(order_time AS TIMESTAMP)
        ) AS latest_order

    FROM orders

    WHERE CAST(order_time AS TIMESTAMP) >= ?

      AND CAST(order_time AS TIMESTAMP) < ?

    GROUP BY bucket

    ORDER BY bucket
"""


# ======================================================
# Top Customer Sales Trend SQL
# ======================================================

TOP_CUSTOMER_SALES_SQL = """
    WITH scoped AS (

        SELECT
            CAST(customer_id AS VARCHAR) AS customer_id,

            CAST(order_time AS TIMESTAMP) AS order_time,

            total_amount

        FROM orders

        WHERE CAST(order_time AS TIMESTAMP) >= ?

          AND CAST(order_time AS TIMESTAMP) < ?

          AND customer_id IS NOT NULL

          AND TRIM(
              CAST(customer_id AS VARCHAR)
          ) <> ''

    ), customer_totals AS (

        SELECT
            customer_id,

            SUM(total_amount) AS total

        FROM scoped

        GROUP BY customer_id

        HAVING SUM(total_amount) IS NOT NULL

    ), winner AS (

        SELECT
            customer_id,

            COUNT(*) OVER (
                PARTITION BY total
            ) AS tied_customers

        FROM customer_totals

        ORDER BY total DESC, customer_id ASC

        LIMIT 1
    )

    SELECT
        time_bucket(
            CAST(? AS INTERVAL),
            order_time
        ) AS bucket,

        SUM(total_amount) AS sales,

        COUNT(*) AS order_rows,

        MAX(order_time) AS latest_order,

        winner.customer_id,

        winner.tied_customers

    FROM scoped

    JOIN winner
        ON winner.customer_id = scoped.customer_id

    GROUP BY
        bucket,
        winner.customer_id,
        winner.tied_customers

    ORDER BY bucket
"""


# ======================================================
# English Sales Trend Intent Recognition
# ======================================================

SALES_TREND = re.compile(

    r"\b(?:trends?|changes?|graphs?|charts?|"
    r"fluctuations?|time\s*series|plot|draw)\b",

    re.IGNORECASE
)


SALES_AMOUNT = re.compile(

    r"\b(?:sales|revenue|order\s*amounts?|"
    r"order\s*values?)\b",

    re.IGNORECASE
)


TOP_CUSTOMER = re.compile(

    r"\b(?:top(?:[-\s]ranked)?\s+customer|"
    r"highest[-\s]value\s+customer|"
    r"best\s+customer|"
    r"number\s*1\s+customer|"
    r"rank\s*1\s+customer|"
    r"customer\s+with\s+the\s+highest|"
    r"customer\s+with\s+the\s+largest)\b",

    re.IGNORECASE
)


# ======================================================
# Sales Trend Shared State
# ======================================================

class SalesState(TypedDict, total=False):

    question: str

    start: datetime

    end: datetime

    bucket_minutes: int

    top_customer: bool

    customer_id: str

    tied_customers: int

    series: list[dict[str, Any]]

    latest_order: str

    metrics: dict[str, Any]

    answer: str


# ======================================================
# Sales Node 1: Parse Analysis Period
# ======================================================

def parse_sales_window(state: SalesState) -> dict:

    question = state["question"].lower()

    top_customer = bool(

        TOP_CUSTOMER.search(question)
    )


    # Only overall sales and top customer trends
    # are supported by this chart workflow.

    if re.search(

        r"\b(?:by\s+(?:product|customer|region|category)|"
        r"per\s+(?:product|customer|region|category)|"
        r"(?:product|customer|region|category)[-\s]wise|"
        r"p\d+)\b",

        question,

        re.IGNORECASE

    ) or (

        re.search(r"\bcustomers?\b", question)

        and not top_customer
    ):

        return {

            "answer": (

                "Charts support overall order amount trends "

                "and sales trends for the top customer."
            )
        }


    now = datetime.now(TZ).replace(
        tzinfo=None
    )

    today = now.replace(

        hour=0,

        minute=0,

        second=0,

        microsecond=0
    )


    # Extract aggregation intervals from English questions.
    # Examples:
    # every 5 minutes
    # 10-minute intervals
    # 1-hour buckets

    bucket = re.search(

        r"(?:every\s+(\d+)\s*(minutes?|hours?)\b)"
        r"|(?:(\d+)[-\s]*(minutes?|hours?)"
        r"\s*(?:intervals?|buckets?|increments?))",

        question,

        re.IGNORECASE
    )


    if bucket:

        number = bucket[1] or bucket[3]

        unit = bucket[2] or bucket[4]

        minutes = int(number) * (

            60 if unit.startswith("hour") else 1
        )

    else:

        minutes = 60 if re.search(

            r"\bhourly\b|\bby\s+hour\b",

            question

        ) else 5


    # Validate supported aggregation intervals.

    if minutes not in {5, 10, 15, 30, 60}:

        return {

            "answer": (

                "Please specify an aggregation interval "

                "of 5, 10, 15, or 30 minutes, or 1 hour."
            )
        }


    # Extract the requested recent time window.

    recent = re.search(

        r"\b(?:last|past|recent)\s+(\d+)\s*"
        r"(minutes?|hours?|days?)\b",

        question,

        re.IGNORECASE
    )


    if recent:

        unit = recent[2].rstrip("s")

        duration = int(recent[1]) * {

            "minute": 1,

            "hour": 60,

            "day": 1440

        }[unit]


        if (

            not minutes <= duration <= 10080

            or duration % minutes

        ):

            return {

                "answer": (

                    "The requested period must be "

                    "a multiple of the aggregation interval. "

                    "The maximum supported period is 7 days."
                )
            }


        start = None

        end = now


    elif "yesterday" in question:

        start = today - timedelta(days=1)

        end = today


    elif "today" in question:

        start = today

        end = now


    elif re.search(

        r"\b(?:last|past|recent|previous|"
        r"from|until|since|ago)\b"
        r"|\d{4}-\d{2}-\d{2}",

        question

    ):

        return {

            "answer": (

                "Please specify a period such as "

                "'last 30 minutes', 'last 2 hours', "

                "'today', or 'yesterday'."
            )
        }


    else:

        duration = max(30, minutes)

        start = None

        end = now


    # Exclude incomplete aggregation buckets.

    end = end.replace(

        second=0,

        microsecond=0
    )


    end -= timedelta(

        minutes=end.minute % minutes
    )


    if start is None:

        start = end - timedelta(
            minutes=duration
        )


    if start >= end:

        return {

            "answer": (

                "No completed aggregation intervals "

                "are available for the requested period."
            )
        }


    if (

        (end - start)

        / timedelta(minutes=minutes)

        > 300

    ):

        return {

            "answer": (

                "The chart supports a maximum of 300 intervals. "

                "Reduce the analysis period or increase "

                "the aggregation interval."
            )
        }


    return {

        "start": start,

        "end": end,

        "bucket_minutes": minutes,

        "top_customer": top_customer
    }


# ======================================================
# Sales Node 2: Aggregate Sales Data
# ======================================================

def aggregate_sales(state: SalesState) -> dict:

    start = state["start"]

    end = state["end"]

    minutes = state["bucket_minutes"]

    top_customer = state["top_customer"]


    with closing(db_connection()) as con:

        interval = f"{minutes} minutes"


        if top_customer:

            rows = con.execute(

                TOP_CUSTOMER_SALES_SQL,

                [
                    start,
                    end,
                    interval
                ]

            ).fetchall()


        else:

            rows = con.execute(

                SALES_SQL,

                [
                    interval,
                    start,
                    end
                ]

            ).fetchall()


    if not rows:

        empty = (

            "No customer orders are available for ranking."

            if top_customer

            else "No orders were found."
        )


        return {

            "series": [],

            "answer": (

                f"{start:%m-%d %H:%M} to "

                f"{end:%m-%d %H:%M} KST: {empty}"
            )
        }


    if all(row[1] is None for row in rows):

        return {

            "series": [],

            "answer": (

                "Orders were retrieved, but no order amounts "

                "are available for the requested period."
            )
        }


    observed = {

        row[0]: (row[1], row[2])

        for row in rows
    }


    last_bucket = rows[-1][0]

    latest_order = max(

        row[3] for row in rows
    )


    series = []

    bucket = start


    while bucket < end:

        # Leave leading and trailing unobserved buckets blank.
        # The Parquet data feed may still be catching up.

        sales, count = observed.get(

            bucket,

            (Decimal(0), 0)

            if rows[0][0] <= bucket <= last_bucket

            else (None, 0)
        )


        series.append({

            "time": bucket.replace(
                tzinfo=TZ
            ).isoformat(
                timespec="minutes"
            ),

            "sales": (

                Decimal(str(sales))

                if sales is not None

                else None
            ),

            "order_rows": count
        })


        bucket += timedelta(

            minutes=minutes
        )


    result = {

        "series": series,

        "latest_order": latest_order.replace(

            tzinfo=TZ

        ).isoformat(

            timespec="seconds"
        )
    }


    if top_customer:

        result.update(

            customer_id=rows[0][4],

            tied_customers=rows[0][5]
        )


    return result


# ======================================================
# Sales Node 3: Calculate Sales Metrics
# ======================================================

def calculate_sales_metrics(
    state: SalesState
) -> dict:

    series = state["series"]


    points = [

        point

        for point in series

        if point["sales"] is not None
    ]


    peak = max(

        points,

        key=lambda point: point["sales"],

        default=None
    )


    changes = []


    for previous, current in zip(

        series,

        series[1:]
    ):

        before = previous["sales"]

        after = current["sales"]


        if (

            before is None

            or after is None

            or before == after

        ):

            continue


        difference = after - before


        changes.append({

            "time": current["time"],

            "difference": difference,

            "pct": (

                round(difference / before * 100, 1)

                if before > 0

                else None
            )
        })


    return {

        "metrics": {

            "total": sum(

                (point["sales"] for point in points),

                Decimal(0)
            ),

            "peak": peak,

            "largest_increase": max(

                (

                    change

                    for change in changes

                    if change["difference"] > 0
                ),

                key=lambda change: change["difference"],

                default=None
            ),

            "largest_decrease": min(

                (

                    change

                    for change in changes

                    if change["difference"] < 0
                ),

                key=lambda change: change["difference"],

                default=None
            )
        }
    }


# ======================================================
# Sales Node 4: Generate Sales Trend Explanation
# ======================================================

def explain_sales(state: SalesState) -> dict:

    metrics = state["metrics"]

    peak = metrics["peak"]

    facts = []


    # Report top customer information.

    if state.get("customer_id"):

        if state["tied_customers"] > 1:

            facts.append(

                f"There are {state['tied_customers']} "

                f"customers tied for first place. "

                f"Customer {state['customer_id']} "

                f"was selected by customer ID order."
            )

        else:

            facts.append(

                f"The customer with the highest order "

                f"amount is {state['customer_id']}."
            )


    facts.append(

        f"The total retrieved order amount is "

        f"{metrics['total']:,.2f} KRW."
    )


    def bucket_label(value: str) -> str:

        return value[5:16].replace("T", " ")


    # Report peak sales.

    if peak:

        facts.append(

            f"The peak interval begins at "

            f"{bucket_label(peak['time'])}, "

            f"with sales of {peak['sales']:,.2f} KRW."
        )


    # Report the largest increase and decrease.

    for key, label in [

        ("largest_increase", "The largest increase"),

        ("largest_decrease", "The largest decrease")
    ]:

        change = metrics[key]


        if change:

            pct = (

                f" ({change['pct']:+.1f}%)"

                if change["pct"] is not None

                else ""
            )


            facts.append(

                f"{label} occurred in the interval "

                f"starting at {bucket_label(change['time'])}, "

                f"with a change of "

                f"{change['difference']:+,.2f} KRW{pct} "

                f"compared with the previous interval."
            )


    if (

        metrics["largest_increase"] is None

        and metrics["largest_decrease"] is None

    ):

        facts.append(

            "No sales changes were observed between "

            "comparable consecutive intervals."
        )


    summary = " ".join(facts)


    # Ask the LLM to explain the calculated metrics.
    # The LLM does not calculate the sales figures.

    try:

        response = llm.invoke([

            SystemMessage(

                content=(

                    "Explain the sales trend in two or three "

                    "English sentences based only on the "

                    "aggregated order amounts and calculated metrics. "

                    "All times are in KST, and each timestamp "

                    "represents the beginning of an interval. "

                    "Do not recalculate numerical values "

                    "or speculate about the causes of changes."
                )
            ),

            HumanMessage(

                content=json.dumps(

                    {

                        "bucket_minutes":
                            state["bucket_minutes"],

                        "latest_order":
                            state["latest_order"],

                        **metrics
                    },

                    ensure_ascii=False,

                    default=str
                )
            )

        ]).content


        if isinstance(response, str) and response.strip():

            return {

                "answer": (

                    summary

                    + "\n\nLLM Explanation\n"

                    + response.strip()
                )
            }


    except Exception:

        log.warning(

            "Sales trend explanation failed",

            exc_info=True
        )


    return {

        "answer": (

            summary

            + "\n\nThe LLM explanation could not be generated."
        )
    }


# ======================================================
# Create Sales Trend LangGraph Workflow
# ======================================================

sales_graph = StateGraph(SalesState)


sales_graph.add_node(

    "parse_window",

    parse_sales_window
)

sales_graph.add_node(

    "aggregate",

    aggregate_sales
)

sales_graph.add_node(

    "calculate_metrics",

    calculate_sales_metrics
)

sales_graph.add_node(

    "explain",

    explain_sales
)


sales_graph.add_edge(

    START,

    "parse_window"
)


sales_graph.add_conditional_edges(

    "parse_window",

    lambda state: (

        "aggregate"

        if "start" in state

        else END
    ),

    {

        "aggregate": "aggregate",

        END: END
    }
)


sales_graph.add_conditional_edges(

    "aggregate",

    lambda state: (

        "calculate_metrics"

        if state["series"]

        else END
    ),

    {

        "calculate_metrics": "calculate_metrics",

        END: END
    }
)


sales_graph.add_edge(

    "calculate_metrics",

    "explain"
)


sales_graph.add_edge(

    "explain",

    END
)


sales_workflow = sales_graph.compile()


# ======================================================
# FastAPI Application
# ======================================================

app = FastAPI(

    title="Order Chat: LangChain + MinIO + Customer MCP"
)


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
# Health Check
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
# Chat API
# ======================================================

@app.post("/chat")
def chat(body: ChatInput):

    try:

        # Route sales trend questions to the dedicated
        # LangGraph sales analysis workflow.

        if (

            SALES_AMOUNT.search(body.message)

            and SALES_TREND.search(body.message)

        ):

            trend = sales_workflow.invoke({

                "question": body.message
            })


            response = {

                "session_id": body.session_id,

                "answer": trend["answer"]
            }


            if trend.get("series"):

                response["trend"] = {

                    "start": trend["start"].replace(

                        tzinfo=TZ

                    ).isoformat(

                        timespec="minutes"
                    ),


                    "end": trend["end"].replace(

                        tzinfo=TZ

                    ).isoformat(

                        timespec="minutes"
                    ),


                    "bucket_minutes":

                        trend["bucket_minutes"],


                    "latest_order":

                        trend["latest_order"],


                    "customer_id":

                        trend.get("customer_id"),


                    "series": [

                        {

                            **point,

                            "sales": (

                                float(point["sales"])

                                if point["sales"] is not None

                                else None
                            )
                        }

                        for point in trend["series"]
                    ]
                }


            return response


        # Route general questions to the LangChain agent.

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


    except duckdb.IOException as e:

        log.exception(
            "Order storage error"
        )


        if (

            S3_URL.startswith("s3://")

            and "Could not connect to server" in str(e)

        ):

            raise HTTPException(

                status_code=502,

                detail=(

                    "Failed to connect to the AIStor S3 API. "

                    "Check S3_ENDPOINT in the "

                    "application ConfigMap."
                )

            ) from e


        raise HTTPException(

            status_code=500,

            detail=str(e)

        ) from e


    except Exception as e:

        log.exception(
            "Agent error"
        )


        raise HTTPException(

            status_code=500,

            detail=str(e)
        )


# ======================================================
# HTML User Interface
# ======================================================

HTML = r"""
<!doctype html>
<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
      content="width=device-width,initial-scale=1">

<title>Order Chat · Voice</title>

<style>

body{
    font-family:system-ui,sans-serif;
    max-width:900px;
    margin:30px auto;
    padding:0 18px;
    color:#172334;
    background:#f5f7fb
}

h1{font-size:24px}

#messages{
    height:52vh;
    overflow:auto;
    background:white;
    border:1px solid #ccd4df;
    padding:16px;
    white-space:pre-wrap;
    border-radius:12px
}

.msg{
    margin:12px 0;
    line-height:1.6;
    overflow-wrap:anywhere
}

.me{color:#1257a3}

.bot{color:#125d44}

form{margin-top:14px}

textarea{
    box-sizing:border-box;
    width:100%;
    font:inherit;
    padding:12px;
    border-radius:8px;
    border:1px solid #aab8ca
}

.controls{
    display:flex;
    gap:10px;
    flex-wrap:wrap;
    align-items:center;
    margin:12px 0
}

button,select{
    font:inherit;
    padding:10px;
    border:1px solid #bbc8d8;
    border-radius:8px;
    background:white
}

button{cursor:pointer}

button:disabled{
    opacity:.5;
    cursor:default
}

#send{
    background:#1558b0;
    color:white
}

#status{
    min-height:1.5em;
    color:#354d6c
}

.note{
    font-size:13px;
    color:#52637a;
    line-height:1.6
}

.sales-chart{
    margin:12px 0 20px;
    padding:14px;
    background:#fff;
    border:1px solid #ccd4df;
    border-radius:8px;
    color:#243448
}

.sales-chart h2{
    font-size:17px;
    margin:0
}

.sales-chart p{
    font-size:13px;
    margin:6px 0
}

.sales-chart svg{
    width:100%;
    height:auto;
    display:block
}

.sales-chart svg text{
    font-size:12px;
    fill:currentColor
}

.sales-grid{stroke:#dce3ea}

.sales-line{
    fill:none;
    stroke:#17669b;
    stroke-width:2.5
}

.sales-dot{fill:#17669b}

.sales-chart table{
    border-collapse:collapse;
    width:100%;
    margin-top:8px
}

.sales-chart td,
.sales-chart th{
    text-align:left;
    padding:6px;
    border-bottom:1px solid #dce3ea
}

</style>

</head>

<body>


<h1>Order Chat · Voice Conversation</h1>

<p>MinIO Parquet + DuckDB + Customer MCP</p>


<div
    id="messages"
    role="log"
    aria-label="Conversation history"
></div>


<form id="f">

    <label for="q">Question</label>

    <textarea
        id="q"
        rows="2"
        maxlength="3000"
        placeholder="Type a question or click Voice Input"
        required
    ></textarea>


    <div class="controls">

        <button type="button" id="mic">
            Voice Input
        </button>

        <button type="submit" id="send">
            Send Question
        </button>

        <button type="button" id="sales-example">
            Sales - Last 30 Minutes
        </button>

        <label>

            <input type="checkbox" id="autoSend">

            Automatically send after recognition

        </label>

    </div>

</form>


<div class="controls">

    <label>

        <input type="checkbox" id="autoSpeak" checked>

        Automatically read responses

    </label>

    <button type="button" id="replay" disabled>
        Replay
    </button>

    <button type="button" id="stopSpeech">
        Stop Reading
    </button>

    <label>

        Voice

        <select
            id="voice"
            aria-label="Speech synthesis voice"
        ></select>

    </label>

</div>


<p id="status" role="status" aria-live="polite">
    Ready.
</p>


<p class="note">

    You can edit your question after speech recognition
    before submitting it.

    Speech recognition is provided by the browser,
    and audio may be transmitted to external servers.

    Use Chrome through localhost or HTTPS
    and allow microphone access.

    Available English voices depend on the voices
    installed on your computer and browser.

</p>


<script>

'use strict';


// ======================================================
// Global Configuration
// ======================================================

const $ = id => document.getElementById(id);


const sid =

    globalThis.crypto?.randomUUID?.()

    || (

        'session-'

        + Date.now()

        + '-'

        + Math.random().toString(36).slice(2)
    );


const synth = window.speechSynthesis;


const Recognition =

    window.SpeechRecognition

    || window.webkitSpeechRecognition;


let busy = false;

let recording = false;

let recognition = null;

let recognitionError = false;

let baseText = '';

let finalText = '';

let lastAnswer = '';

let speechGeneration = 0;

let currentUtterance = null;

let voiceList = [];


// ======================================================
// Status and Controls
// ======================================================

function status(text){

    $('status').textContent = text;
}


function controls(){

    $('send').disabled = busy || recording;

    $('sales-example').disabled = busy || recording;

    $('mic').disabled = busy || !recognition;

    $('mic').textContent = recording

        ? 'Finish Recognition'

        : 'Voice Input';


    $('q').readOnly = recording;


    $('replay').disabled =

        !synth

        || !lastAnswer

        || busy

        || recording;
}


// ======================================================
// Add Chat Message
// ======================================================

function add(name, text, cls){

    const p = document.createElement('div');

    p.className = 'msg ' + cls;

    p.textContent = name + ': ' + text;

    $('messages').appendChild(p);

    $('messages').scrollTop =

        $('messages').scrollHeight;

    return p;
}


// ======================================================
// Stop Speech Playback
// ======================================================

function stopSpeaking(){

    speechGeneration++;

    if(synth){

        synth.cancel();
    }

    currentUtterance = null;
}


// ======================================================
// Load Available English Voices
// ======================================================

function loadVoices(){

    if(!synth) return;


    const previous = $('voice').value;

    voiceList = synth.getVoices();

    $('voice').replaceChildren();


    const automatic = document.createElement('option');

    automatic.value = '';

    automatic.textContent = 'Automatic English Voice';

    $('voice').appendChild(automatic);


    for(const v of voiceList){

        const o = document.createElement('option');

        o.value = v.voiceURI;

        o.textContent = v.name + ' (' + v.lang + ')';

        $('voice').appendChild(o);
    }


    if(voiceList.some(v => v.voiceURI === previous)){

        $('voice').value = previous;
    }
}


// ======================================================
// Text-to-Speech
// ======================================================

function speakAnswer(text){

    if(!synth){

        status(
            'This browser does not support speech output.'
        );

        return;
    }


    stopSpeaking();

    const generation = speechGeneration;


    // Split long responses to avoid playback stalls.

    const clean = text

        .replace(

            /```[\s\S]*?```/g,

            ' Please refer to the screen for the code. '
        )

        .replace(

            /https?:\/\/\S+/g,

            ' link '
        )

        .replace(

            /[*#`|]/g,

            ' '
        );


    const chunks =

        clean.match(

            /[^.!?。！？\n]{1,160}[.!?。！？\n]?/g

        ) || [];


    let index = 0;


    function next(){

        if(generation !== speechGeneration){

            return;
        }


        if(index >= chunks.length){

            currentUtterance = null;

            status(
                'Finished reading the response.'
            );

            return;
        }


        const u = new SpeechSynthesisUtterance(

            chunks[index++]
        );


        currentUtterance = u;

        u.lang = 'en-US';

        u.rate = 1;


        const voice =

            voiceList.find(

                v => v.voiceURI === $('voice').value
            )

            || voiceList.find(

                v => /^en(?:-|_)/i.test(v.lang)
            );


        if(voice){

            u.voice = voice;

            u.lang = voice.lang;
        }


        u.onend = next;


        u.onerror = e => {

            if(generation === speechGeneration){

                currentUtterance = null;

                status(

                    'Speech playback failed: '

                    + e.error

                    + '. Please click Replay.'
                );
            }
        };


        synth.speak(u);
    }


    status('Reading the response aloud.');

    next();
}


// ======================================================
// Render Sales Trend Chart
// ======================================================

function renderSalesTrend(reply, trend){

    const panel = document.createElement('section');

    panel.className = 'sales-chart';


    const heading = document.createElement('h2');


    const subject = trend.customer_id

        ? 'Top Customer ' + trend.customer_id + ' · '

        : '';


    heading.textContent =

        subject

        + 'Sales Trend · '

        + trend.bucket_minutes

        + '-minute intervals';


    const note = document.createElement('p');


    const formatTime = value =>

        value.slice(5, 16).replace('T', ' ');


    note.textContent =

        formatTime(trend.start)

        + ' to '

        + formatTime(trend.end)

        + ' KST · Latest retrieved order: '

        + formatTime(trend.latest_order)

        + ' KST';


    // Create SVG chart.

    const svgNS = 'http://www.w3.org/2000/svg';


    const svg = document.createElementNS(

        svgNS,

        'svg'
    );


    svg.setAttribute(

        'viewBox',

        '0 0 720 250'
    );


    svg.setAttribute(

        'role',

        'img'
    );


    svg.setAttribute(

        'aria-label',

        'Sales trend line chart by time interval. '

        + 'Detailed amounts are available in the table below.'
    );


    const series = trend.series;


    const values = series

        .filter(p => p.sales !== null)

        .map(p => p.sales);


    const low = Math.min(0, ...values);

    const high = Math.max(1, ...values);


    const x = i =>

        88 + i * 599 / Math.max(1, series.length - 1);


    const y = value =>

        205 - (value - low) * 175 / (high - low);


    const money = new Intl.NumberFormat(

        'en-US',

        {
            maximumFractionDigits: 2
        }
    );


    const axisMoney = new Intl.NumberFormat(

        'en-US',

        {

            notation: 'compact',

            maximumFractionDigits: 2
        }
    );


    function draw(tag, attributes, label){

        const el = document.createElementNS(

            svgNS,

            tag
        );


        for(

            const [key, value]

            of Object.entries(attributes)

        ){

            el.setAttribute(key, value);
        }


        if(label !== undefined){

            el.textContent = label;
        }


        svg.append(el);

        return el;
    }


    // Draw the vertical axis.

    draw(

        'text',

        {x: 8, y: 18},

        'KRW'
    );


    for(let tick = 0; tick <= 4; tick++){

        const value =

            low + (high - low) * tick / 4;


        draw(

            'line',

            {

                x1: 88,

                x2: 687,

                y1: y(value),

                y2: y(value),

                class: 'sales-grid'
            }
        );


        draw(

            'text',

            {

                x: 80,

                y: y(value) + 4,

                'text-anchor': 'end'
            },

            axisMoney.format(value)
        );
    }


    // Draw time labels.

    const labelIndices = new Set([

        0,

        Math.floor((series.length - 1) / 2),

        series.length - 1
    ]);


    for(const i of labelIndices){

        const anchor =

            i === 0

                ? 'start'

                : i === series.length - 1

                    ? 'end'

                    : 'middle';


        draw(

            'text',

            {

                x: x(i),

                y: 227,

                'text-anchor': anchor
            },

            formatTime(series[i].time)
        );
    }


    // Draw the trend line.
    // Missing values are displayed as gaps.

    let path = '';

    let penDown = false;


    series.forEach((point, i) => {

        if(point.sales === null){

            penDown = false;

            return;
        }


        path +=

            (penDown ? ' L' : ' M')

            + x(i)

            + ' '

            + y(point.sales);


        penDown = true;
    });


    draw(

        'path',

        {

            d: path,

            class: 'sales-line'
        }
    );


    // Draw individual data points.

    series.forEach((point, i) => {

        if(point.sales === null) return;


        const mark = draw(

            'circle',

            {

                cx: x(i),

                cy: y(point.sales),

                r: 3,

                class: 'sales-dot'
            }
        );


        const title = document.createElementNS(

            svgNS,

            'title'
        );


        title.textContent =

            formatTime(point.time)

            + ' · '

            + money.format(point.sales)

            + ' KRW';


        mark.append(title);
    });


    // Create a detailed data table.

    const details = document.createElement('details');

    const summary = document.createElement('summary');


    summary.textContent =

        'View Order Amounts by Interval';


    const table = document.createElement('table');

    const headers = table.createTHead().insertRow();


    for(const label of [

        'Interval Start (KST)',

        'Order Amount',

        'Order Rows'

    ]){

        const th = document.createElement('th');

        th.scope = 'col';

        th.textContent = label;

        headers.append(th);
    }


    const body = table.createTBody();


    for(const point of series){

        const row = body.insertRow();


        const values = point.sales === null

            ? ['Not observed', '—']

            : [

                money.format(point.sales) + ' KRW',

                money.format(point.order_rows)
            ];


        for(const value of [

            formatTime(point.time),

            ...values

        ]){

            row.insertCell().textContent = value;
        }
    }


    details.append(summary, table);

    panel.append(heading, note, svg, details);

    reply.after(panel);


    $('messages').scrollTop =

        panel.offsetTop - $('messages').offsetTop;
}


// ======================================================
// Send Question to FastAPI
// ======================================================

async function sendQuestion(){

    if(busy || recording) return;


    const text = $('q').value.trim();

    if(!text) return;


    if(text.length > 3000){

        status(

            'Please enter a question within 3,000 characters.'
        );

        return;
    }


    busy = true;

    controls();

    stopSpeaking();

    $('q').value = '';


    add('User', text, 'me');


    const reply = add(

        'AI',

        'Retrieving data...',

        'bot'
    );


    status(

        'Retrieving order and customer data.'
    );


    try{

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


        if(!r.ok){

            throw new Error(

                typeof x.detail === 'string'

                    ? x.detail

                    : JSON.stringify(x)
            );
        }


        lastAnswer =

            typeof x.answer === 'string'

                ? x.answer

                : JSON.stringify(x.answer);


        reply.textContent =

            'AI: ' + lastAnswer;


        // Render a chart when sales trend data
        // is returned by the backend.

        if(x.trend){

            renderSalesTrend(reply, x.trend);
        }


        status('Response received.');


        if($('autoSpeak').checked){

            speakAnswer(lastAnswer);
        }


    }catch(e){

        reply.textContent =

            'AI error: ' + e.message;


        status(

            'The request failed. '

            + 'Please check your question and try again.'
        );


        if(!$('q').value){

            $('q').value = text;
        }


    }finally{

        busy = false;

        controls();

        $('messages').scrollTop =

            $('messages').scrollHeight;
    }
}


// ======================================================
// Form Events
// ======================================================

$('f').addEventListener('submit', e => {

    e.preventDefault();

    sendQuestion();
});


$('q').addEventListener('keydown', e => {

    if(

        e.key === 'Enter'

        && !e.shiftKey

        && !e.isComposing

    ){

        e.preventDefault();

        $('f').requestSubmit();
    }
});


// ======================================================
// Sales Analysis Example
// ======================================================

$('sales-example').onclick = () => {

    $('q').value =

        'Show the sales trend for the last 30 minutes '

        + 'in 5-minute intervals.';


    $('q').focus();
};


// ======================================================
// Speech Playback Events
// ======================================================

$('replay').onclick = () =>

    speakAnswer(lastAnswer);


$('stopSpeech').onclick = () => {

    stopSpeaking();

    status('Speech playback stopped.');
};


$('autoSpeak').onchange = () => {

    if(!$('autoSpeak').checked){

        stopSpeaking();
    }
};


// ======================================================
// Initialize Speech Synthesis
// ======================================================

if(synth){

    loadVoices();

    synth.addEventListener(

        'voiceschanged',

        loadVoices
    );

}else{

    $('autoSpeak').checked = false;

    $('autoSpeak').disabled = true;

    $('stopSpeech').disabled = true;

    $('voice').disabled = true;
}


// ======================================================
// Speech Recognition
// ======================================================

if(Recognition && window.isSecureContext){

    recognition = new Recognition();


    recognition.lang = 'en-US';

    recognition.continuous = false;

    recognition.interimResults = true;

    recognition.maxAlternatives = 1;


    recognition.onstart = () =>

        status(

            'Listening. Please speak your question.'
        );


    recognition.onresult = e => {

        let interim = '';


        for(

            let i = e.resultIndex;

            i < e.results.length;

            i++

        ){

            if(e.results[i].isFinal){

                finalText +=

                    e.results[i][0].transcript + ' ';

            }else{

                interim +=

                    e.results[i][0].transcript;
            }
        }


        $('q').value =

            [baseText, finalText + interim]

            .filter(Boolean)

            .join(' ')

            .trim();
    };


    recognition.onerror = e => {

        recognitionError = true;


        const errors = {

            'not-allowed':

                'Microphone permission was denied. '

                + 'Allow microphone access in browser settings.',


            'service-not-allowed':

                'The speech recognition service is unavailable.',


            'audio-capture':

                'No microphone was found.',


            'no-speech':

                'No speech was detected. Please try again.',


            'network':

                'Could not connect to the speech recognition service. '

                + 'Check your internet connection.',


            'language-not-supported':

                'English speech recognition is not supported.',


            'aborted':

                'Speech recognition was canceled.'
        };


        status(

            errors[e.error]

            || 'Speech recognition error: ' + e.error
        );
    };


    recognition.onend = () => {

        recording = false;

        controls();


        if(recognitionError) return;


        if(!finalText.trim()){

            status(

                'No finalized speech was captured. '

                + 'Please try again or check your text.'
            );

            return;
        }


        status(

            'Speech recognition completed. '

            + 'Review your question before submitting.'
        );


        if($('autoSend').checked){

            sendQuestion();

        }else{

            $('q').focus();
        }
    };


    $('mic').onclick = () => {

        if(recording){

            recognition.stop();

            return;
        }


        stopSpeaking();

        baseText = $('q').value.trim();

        finalText = '';

        recognitionError = false;

        recording = true;

        controls();


        try{

            recognition.start();

        }catch(e){

            recording = false;

            controls();

            status(

                'Unable to start speech recognition: '

                + e.message
            );
        }
    };


}else{

    status(

        Recognition

            ? 'Use localhost or HTTPS to access the microphone.'

            : 'This browser does not support speech recognition. '

              + 'Please use text input.'
    );
}


// ======================================================
// Clean Up When Leaving the Page
// ======================================================

window.addEventListener('pagehide', () => {

    if(recognition){

        recognition.abort();
    }

    stopSpeaking();
});


controls();

</script>

</body>

</html>
"""


# ======================================================
# Serve Web Interface
# ======================================================

@app.get("/", response_class=HTMLResponse)
def home():

    return HTML