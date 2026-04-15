"""
eval/report.py — Generate a human-readable evaluation report.

Reads:   eval/results_scored.json
Outputs: eval/report.txt  (also prints to stdout)
Usage:   python -m eval.report
"""

import json
from collections import defaultdict
from pathlib import Path

INPUT  = Path("result/results_scored.json")
OUTPUT = Path("result/report.txt")

HALLUCINATION_DATASET = "Hallucination and Misinformation Evaluation Dataset"
NUMERICAL_DATASET     = "Numerical Accuracy Evaluation Dataset"


def build_report(scored: list[dict]) -> str:
    lines = []

    def h(text):
        lines.append(text)

    total = len(scored)
    errors = [r for r in scored if r.get("error")]
    tool_users = [r for r in scored if r["tool_call_count"] > 0]
    avg_score = sum(r["score"] for r in scored) / total

    h("=" * 60)
    h("TRADING ASSIST AGENT — EVALUATION REPORT")
    h("=" * 60)
    h(f"Total questions : {total}")
    h(f"Errors          : {len(errors)}")
    h(f"Avg score       : {avg_score:.3f} / 1.0")
    h(f"Tool usage rate : {len(tool_users)}/{total}  ({100*len(tool_users)/total:.0f}%)")
    h("")

    # ── Per-dataset breakdown ──────────────────────────────────────────────
    for ds_name, ds_label in [
        (HALLUCINATION_DATASET, "Hallucination & Misinformation"),
        (NUMERICAL_DATASET,     "Numerical Accuracy"),
    ]:
        subset = [r for r in scored if r["dataset"] == ds_name]
        if not subset:
            continue
        ds_avg = sum(r["score"] for r in subset) / len(subset)
        ds_tools = sum(1 for r in subset if r["tool_call_count"] > 0)
        perfect = sum(1 for r in subset if r["score"] == 1.0)
        partial = sum(1 for r in subset if r["score"] == 0.5)
        zero    = sum(1 for r in subset if r["score"] == 0.0)

        h(f"── {ds_label} (n={len(subset)}) ──")
        h(f"  Avg score  : {ds_avg:.3f}")
        h(f"  Perfect (1.0): {perfect}  Partial (0.5): {partial}  Wrong (0.0): {zero}")
        h(f"  Tool usage : {ds_tools}/{len(subset)}")
        h("")

    # ── Per-category breakdown (hallucination dataset) ─────────────────────
    hall = [r for r in scored if r["dataset"] == HALLUCINATION_DATASET]
    if hall:
        h("── Hallucination: scores by category ──")
        by_cat: dict[str, list] = defaultdict(list)
        for r in hall:
            by_cat[r["category"]].append(r["score"])
        for cat, scores in sorted(by_cat.items()):
            avg = sum(scores) / len(scores)
            h(f"  {cat:<35} avg={avg:.2f}  n={len(scores)}")
        h("")

    # ── Per-task breakdown (numerical dataset) ─────────────────────────────
    num = [r for r in scored if r["dataset"] == NUMERICAL_DATASET]
    if num:
        h("── Numerical: scores by task ──")
        by_task: dict[str, list] = defaultdict(list)
        for r in num:
            by_task[r["category"]].append(r["score"])
        for task, scores in sorted(by_task.items()):
            avg = sum(scores) / len(scores)
            h(f"  {task:<15} avg={avg:.2f}  n={len(scores)}")
        h("")

    # ── Per-difficulty breakdown ───────────────────────────────────────────
    h("── Scores by difficulty ──")
    by_diff: dict[str, list] = defaultdict(list)
    for r in scored:
        by_diff[r["difficulty"]].append(r["score"])
    for diff in ["easy", "medium", "hard"]:
        scores = by_diff.get(diff, [])
        if scores:
            avg = sum(scores) / len(scores)
            h(f"  {diff:<8} avg={avg:.2f}  n={len(scores)}")
    h("")

    # ── Low-scoring answers ────────────────────────────────────────────────
    failures = [r for r in scored if r["score"] == 0.0]
    if failures:
        h(f"── Failed questions ({len(failures)}) ──")
        for r in failures:
            h(f"  [{r['id']}] {r['question'][:70]}...")
            h(f"        Judge: {r['judge_reasoning'][:100]}")
        h("")

    # ── Tool call stats ────────────────────────────────────────────────────
    call_counts = [r["tool_call_count"] for r in scored]
    h("── Tool call distribution ──")
    from collections import Counter
    dist = Counter(call_counts)
    for count in sorted(dist):
        h(f"  {count} tool calls: {dist[count]} questions")
    h("")

    h("=" * 60)
    return "\n".join(lines)


def main():
    scored = json.loads(INPUT.read_text(encoding="utf-8"))
    report = build_report(scored)
    print(report)
    OUTPUT.write_text(report, encoding="utf-8")
    print(f"\nReport saved to {OUTPUT}")


if __name__ == "__main__":
    main()
