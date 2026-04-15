"""
eval/judge.py — LLM-as-Judge: score each agent answer against ground truth.

Reads:   eval/results_raw.json
Outputs: eval/results_scored.json
Usage:   python -m eval.judge
"""

import json
import os
import time
import argparse
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from tqdm import tqdm

load_dotenv()

JUDGE_MODEL = "gemini-3.1-flash-lite-preview"

JUDGE_PROMPT = """\
You are a strict financial data evaluation judge. Your job is to score an AI agent's answer against the ground truth for a financial question.

Scoring rubric:
- 1.0: Numerically correct (within tolerance) AND all required fields present AND correct period/context
- 0.5: Correct methodology or partially correct — e.g. right value but wrong period, OR correct approach but minor arithmetic error, OR missing one required field
- 0.0: Wrong value, hallucinated number, missing answer, or refused to answer

Tolerance for numerical values:
- Percentage returns: ±0.50 percentage points
- Ratios / correlations: ±0.02
- Revenue / EPS / prices: ±1% of the ground truth value

---
QUESTION:
{question}

REQUIRED FIELDS:
{required_fields}

GROUND TRUTH:
{ground_truth}

AGENT ANSWER:
{agent_answer}

---
Reply in this exact JSON format (no markdown, no extra text):
{{"score": <0.0 or 0.5 or 1.0>, "reasoning": "<1-2 sentence explanation>"}}
"""


def score_one(llm, entry: dict) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=entry["question"],
        required_fields=json.dumps(entry["required_fields"]),
        ground_truth=json.dumps(entry["ground_truth"], indent=2),
        agent_answer=entry["agent_answer"] or "(no answer)",
    )
    msg = llm.invoke([HumanMessage(content=prompt)])
    content = msg.content
    if isinstance(content, list):
        content = "\n".join(
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    raw = content.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        parsed = json.loads(raw)
        score = float(parsed["score"])
        reasoning = parsed.get("reasoning", "")
    except Exception:
        score = 0.0
        reasoning = f"Judge parse error: {raw[:200]}"

    return {**entry, "score": score, "judge_reasoning": reasoning}


def run_judge(input_path: Path, output_path: Path, delay_seconds: float = 1.0):
    results = json.loads(input_path.read_text(encoding="utf-8"))
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")

    llm = ChatGoogleGenerativeAI(
        model=JUDGE_MODEL,
        temperature=0.0,
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
    )

    scored = []
    bar = tqdm(results, ncols=80, unit="q",
               bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}]")

    for entry in bar:
        qid = entry["id"]
        bar.set_description(qid)

        # Retry up to 3 times on 503
        for attempt in range(3):
            try:
                result = score_one(llm, entry)
                break
            except Exception as e:
                if attempt < 2 and ("503" in str(e) or "UNAVAILABLE" in str(e)):
                    time.sleep(10)
                else:
                    result = {**entry, "score": 0.0, "judge_reasoning": f"Judge error: {e}"}
                    break

        scored.append(result)
        bar.set_postfix(score=f"{result['score']:.1f}",
                        avg=f"{sum(r['score'] for r in scored)/len(scored):.3f}")
        time.sleep(delay_seconds)

    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(scored, indent=2, ensure_ascii=False), encoding="utf-8")

    avg = sum(r["score"] for r in scored) / len(scored)
    print(f"\nAverage score: {avg:.3f} / 1.0  |  Saved → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="result/results_raw.json")
    parser.add_argument("--output", default="result/results_scored.json")
    parser.add_argument("--delay",  type=float, default=1.0)
    args = parser.parse_args()
    run_judge(Path(args.input), Path(args.output), args.delay)
