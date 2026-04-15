"""
Analyst Agent — the core reasoning layer of the Trading Assist system.

Responsibilities:
  1. Receive a rebalancing query (portfolio + macro scenario)
  2. Call financial tools to fetch data and compute statistics
  3. Return a structured rebalancing recommendation backed by numbers

The agent uses a ReAct (Reason + Act) loop via LangGraph's create_react_agent.
Tool calls are logged so the eval pipeline can verify tool usage rate.
"""

import os
import json
from typing import Any

from dotenv import load_dotenv
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, SystemMessage

from tools.financial_tools import TOOLS

load_dotenv()


def _build_llm(model: str, temperature: float):
    """Return a LangChain chat model for the given model string.

    Supported prefixes:
      - "ollama/<name>"  → ChatOllama
      - anything else    → ChatGoogleGenerativeAI (Gemini)
    """
    if model.startswith("ollama/"):
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model[len("ollama/"):], temperature=temperature)
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=os.environ.get("GOOGLE_API_KEY"),
        )

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a portfolio rebalancing analyst. Your job is to give
long-horizon rebalancing advice (1-year+ holding periods) for an existing portfolio
based on historical annual/quarterly financial data and macro market events.

MANDATORY TOOL USAGE — NO EXCEPTIONS:
1. NEVER write a number (%, ratio, dollar, return) that did not come from a tool call.
   If you know the answer from memory, you still MUST call the tool to verify.
2. For ANY statistical calculation (mean, variance, Sharpe ratio, correlation,
   portfolio return) you MUST call the corresponding computation tool:
   - compute_sharpe_ratio       → for Sharpe ratios and std dev
   - compute_correlation_matrix → for correlations between assets
   - compute_portfolio_variance → for portfolio risk metrics
   - compute_portfolio_return   → for weighted portfolio returns
   - get_annual_returns         → FIRST, to fetch the raw return data
3. The correct workflow for a computation question is ALWAYS:
   Step 1: call get_annual_returns to fetch data
   Step 2: call the relevant computation tool with that data
   Step 3: present results with tool-sourced numbers only
4. Structure your final answer as:
   - DATA RETRIEVED: key figures from tool calls
   - ANALYSIS: what the numbers mean in the macro context
   - RECOMMENDATION: specific weight adjustments with rationale

Portfolio being analyzed (fixed for this session):
  AAPL 20% | MSFT 20% | NVDA 20% | SPY 25% | BND 15%
"""

# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def build_analyst_agent(model: str = "gemini-3.1-flash-lite-preview", temperature: float = 0.0):
    """
    Build and return a LangGraph ReAct agent with financial tools bound.

    Args:
        model:       Model ID. Use "ollama/<name>" for local Ollama models,
                     or a Gemini model ID otherwise.
        temperature: 0.0 for deterministic outputs (important for eval)

    Returns:
        A compiled LangGraph agent (supports .invoke and .stream)
    """
    llm = _build_llm(model, temperature)
    agent = create_react_agent(
        model=llm,
        tools=TOOLS,
        prompt=SYSTEM_PROMPT,
    )
    return agent


# ---------------------------------------------------------------------------
# Run helper with tool-call logging
# ---------------------------------------------------------------------------

def run_analyst(query: str, agent=None) -> dict:
    """
    Run the analyst agent on a query and return response + tool call log.

    Args:
        query: The user's rebalancing question or eval question
        agent: Pre-built agent (optional; builds a new one if not provided)

    Returns:
        {
          "answer":     str,           # final text response
          "tool_calls": list[dict],    # [{tool, input, output}, ...]
          "tool_call_count": int
        }
    """
    if agent is None:
        agent = build_analyst_agent()

    messages = [HumanMessage(content=query)]
    result = agent.invoke(
        {"messages": messages},
        config={"recursion_limit": 15},
    )

    # Extract final answer (last AIMessage)
    final_answer = ""
    tool_calls = []

    for msg in result["messages"]:
        cls = type(msg).__name__

        if cls == "AIMessage":
            # Gemini returns content as list[dict] or str
            if msg.content:
                if isinstance(msg.content, str):
                    final_answer = msg.content
                elif isinstance(msg.content, list):
                    # Extract text blocks; ignore tool_use/tool_result blocks
                    text_parts = [
                        block["text"] for block in msg.content
                        if isinstance(block, dict) and block.get("type") == "text"
                    ]
                    if text_parts:
                        final_answer = "\n".join(text_parts)
            # Capture tool invocations from this message
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append({
                        "tool":  tc["name"],
                        "input": tc["args"],
                    })

        elif cls == "ToolMessage":
            # Attach output to the most recent tool_call entry
            if tool_calls:
                try:
                    tool_calls[-1]["output"] = json.loads(msg.content)
                except (json.JSONDecodeError, TypeError):
                    tool_calls[-1]["output"] = msg.content

    return {
        "answer":          final_answer,
        "tool_calls":      tool_calls,
        "tool_call_count": len(tool_calls),
    }
