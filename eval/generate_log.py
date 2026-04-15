"""
eval/generate_log.py — Generate a detailed human-readable eval log.

Shows for each question: question, tool calls (input/output), final answer,
ground truth, judge score and reasoning.

Reads:   eval/results_scored.json
Outputs: eval/eval_log.txt
Usage:   python -m eval.generate_log
"""

import json
from pathlib import Path

INPUT  = Path("result/results_scored.json")
OUTPUT = Path("result/eval_log.txt")


def fmt_json(obj, indent=6):
    return json.dumps(obj, indent=2, ensure_ascii=False).replace(
        "\n", "\n" + " " * indent
    )


def main():
    scored = json.loads(INPUT.read_text(encoding="utf-8"))
    lines = []

    lines.append("=" * 80)
    lines.append("TRADING ASSIST AGENT — DETAILED EVALUATION LOG")
    lines.append(f"Total questions: {len(scored)}")
    lines.append("=" * 80)

    for r in scored:
        lines.append("")
        lines.append("-" * 80)
        lines.append(f"[{r['id']}]  score={r['score']}  dataset={r['dataset']}")
        lines.append(f"Category: {r['category']}  Difficulty: {r['difficulty']}")
        lines.append(f"Question: {r['question']}")
        lines.append("")

        # Agent Trace (full reasoning chain)
        trace = r.get("agent_trace", [])
        if trace:
            lines.append(f"  === Agent Trace ({len(trace)} steps) ===")
            for step in trace:
                role = step.get("role", "?")
                sn = step.get("step", "?")

                if role == "user":
                    content = step.get("content", "")
                    if len(content) > 300:
                        content = content[:300] + "..."
                    lines.append(f"    Step {sn} [USER]: {content}")

                elif role == "agent":
                    thought = step.get("thought", "")
                    action = step.get("action", [])
                    if thought:
                        t = thought if len(thought) <= 500 else thought[:500] + "..."
                        lines.append(f"    Step {sn} [AGENT THOUGHT]:")
                        for tl in t.split("\n"):
                            lines.append(f"      {tl}")
                    if action:
                        for a in action:
                            lines.append(f"    Step {sn} [AGENT ACTION]: call {a['tool']}")
                            lines.append(f"      Input: {fmt_json(a['input'], 13)}")

                elif role == "tool":
                    obs = step.get("observation", "")
                    obs_str = fmt_json(obs, 13) if isinstance(obs, (dict, list)) else str(obs)
                    if len(obs_str) > 500:
                        obs_str = obs_str[:500] + " ... (truncated)"
                    tname = step.get("tool_name", "")
                    lines.append(f"    Step {sn} [TOOL RESULT] ({tname}):")
                    lines.append(f"      {obs_str}")

                lines.append("")
            lines.append(f"  === End Trace ===")
        else:
            # Fallback: show tool calls + answer if no trace
            if r["tool_calls"]:
                lines.append(f"  Tool Calls ({r['tool_call_count']}):")
                for i, tc in enumerate(r["tool_calls"], 1):
                    lines.append(f"    [{i}] {tc['tool']}")
                    lines.append(f"      Input:  {fmt_json(tc['input'], 14)}")
                    output = tc.get("output", "N/A")
                    out_str = fmt_json(output, 14) if isinstance(output, (dict, list)) else str(output)
                    if len(out_str) > 600:
                        out_str = out_str[:600] + " ... (truncated)"
                    lines.append(f"      Output: {out_str}")
                lines.append("")
            else:
                lines.append("  Tool Calls: (none)")
                lines.append("")

            answer = r["agent_answer"] or "(no answer)"
            if len(answer) > 1000:
                answer = answer[:1000] + " ... (truncated)"
            lines.append(f"  Agent Answer:")
            for line in answer.split("\n"):
                lines.append(f"    {line}")
            lines.append("")

        # Ground truth
        lines.append(f"  Ground Truth:")
        lines.append(f"    Required fields: {r['required_fields']}")
        gt_str = fmt_json(r["ground_truth"], 4)
        lines.append(f"    {gt_str}")
        lines.append("")

        # Judge
        lines.append(f"  Judge Score: {r['score']}")
        lines.append(f"  Judge Reasoning: {r.get('judge_reasoning', 'N/A')}")

        if r.get("error"):
            lines.append(f"  ERROR: {r['error']}")

    lines.append("")
    lines.append("=" * 80)
    lines.append("END OF LOG")
    lines.append("=" * 80)

    text = "\n".join(lines)
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Log saved to {OUTPUT} ({len(scored)} questions, {len(text)} chars)")


if __name__ == "__main__":
    main()
