"""
Orchestrator — entry point for the Trading Assist Agent.

Combines:
  1. Memory (user profile + past history from ChromaDB)
  2. Analyst Agent (ReAct loop with financial tools)

Usage:
  from agent.orchestrator import run
  result = run("Given our portfolio, how should we rebalance after 2022's rate hikes?")
  print(result["answer"])
"""

import os
from dotenv import load_dotenv
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

from tools.financial_tools import TOOLS
from memory.user_profile import profile_to_context, retrieve_similar_history, add_history_entry
from agent.analyst_agent import run_analyst, build_analyst_agent, _build_llm

load_dotenv()

DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"

# ---------------------------------------------------------------------------
# Orchestrator system prompt (extends analyst prompt with memory context)
# ---------------------------------------------------------------------------

_BASE_SYSTEM = """You are a portfolio rebalancing analyst. Your job is to give
long-horizon rebalancing advice (1-year+ holding periods) based on historical
annual/quarterly financial data and macro market events.

CRITICAL RULES:
1. You MUST call the provided financial tools for ANY numerical calculation or
   data retrieval involving price returns, correlations, Sharpe ratios, or
   portfolio statistics. Never state such a number from memory.
2. For factual knowledge questions (revenue, EPS, operating margin, Fed rate
   decisions, ETF holdings, earnings dates) you may answer from your training
   knowledge — do NOT force a tool call when no appropriate tool exists.
3. After fetching price data, call computation tools to produce numbers.
4. Structure your final answer as:
   - DATA RETRIEVED: key figures (from tools or cited knowledge)
   - ANALYSIS: what the numbers mean in the macro context
   - RECOMMENDATION: specific weight adjustments with rationale
5. Do not give real-time trading advice. Focus on long-horizon rebalancing.
"""


def _build_system_prompt(user_id: str, query: str) -> str:
    """Inject user profile + relevant history into the system prompt."""
    profile_ctx = profile_to_context(user_id)
    history = retrieve_similar_history(user_id, query, n_results=2)

    history_ctx = ""
    if history:
        history_ctx = "\nRelevant past rebalancing decisions:\n"
        for h in history:
            history_ctx += f"  - {h['metadata']['date']}: {h['document'][:200]}\n"

    return _BASE_SYSTEM + "\n" + profile_ctx + history_ctx


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def run(
    query:   str,
    user_id: str = "test_user",
    save_to_memory: bool = True,
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    Run the full Trading Assist pipeline for a user query.

    Args:
        query:          The rebalancing question or scenario
        user_id:        User identifier (loads profile from memory)
        save_to_memory: If True, saves the recommendation to history

    Returns:
        {
          "answer":          str,
          "tool_calls":      list[dict],
          "tool_call_count": int,
          "user_id":         str,
        }
    """
    system_prompt = _build_system_prompt(user_id, query)

    llm = _build_llm(model, temperature=0.0)
    agent = create_react_agent(
        model=llm,
        tools=TOOLS,
        prompt=system_prompt,
    )

    import json
    messages = [HumanMessage(content=query)]
    result   = agent.invoke(
        {"messages": messages},
        config={"recursion_limit": 15},
    )

    final_answer = ""
    tool_calls   = []
    agent_trace  = []   # Full reasoning trace

    step_num = 0
    for msg in result["messages"]:
        cls = type(msg).__name__

        if cls == "HumanMessage":
            agent_trace.append({
                "step": step_num, "role": "user",
                "content": msg.content if isinstance(msg.content, str) else str(msg.content),
            })
            step_num += 1

        elif cls == "AIMessage":
            # Extract text content
            text = ""
            if msg.content:
                if isinstance(msg.content, str):
                    text = msg.content
                    final_answer = msg.content
                elif isinstance(msg.content, list):
                    text_parts = [
                        b["text"] for b in msg.content
                        if isinstance(b, dict) and b.get("type") == "text"
                    ]
                    if text_parts:
                        text = "\n".join(text_parts)
                        final_answer = text

            # Extract tool calls
            tc_list = []
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append({"tool": tc["name"], "input": tc["args"]})
                    tc_list.append({"tool": tc["name"], "input": tc["args"]})

            trace_entry = {"step": step_num, "role": "agent"}
            if text:
                trace_entry["thought"] = text
            if tc_list:
                trace_entry["action"] = tc_list
            agent_trace.append(trace_entry)
            step_num += 1

        elif cls == "ToolMessage":
            try:
                parsed = json.loads(msg.content)
            except (json.JSONDecodeError, TypeError):
                parsed = msg.content
            # Attach output to last tool_call
            if tool_calls and "output" not in tool_calls[-1]:
                tool_calls[-1]["output"] = parsed
            agent_trace.append({
                "step": step_num, "role": "tool",
                "tool_name": getattr(msg, "name", ""),
                "observation": parsed,
            })
            step_num += 1

    if save_to_memory and final_answer:
        add_history_entry(user_id, scenario=query[:200], recommendation=final_answer[:500])

    return {
        "answer":          final_answer,
        "tool_calls":      tool_calls,
        "tool_call_count": len(tool_calls),
        "agent_trace":     agent_trace,
        "user_id":         user_id,
    }
