"""
eval/run_eval.py — Run all 40 eval questions through the Trading Assist Agent.

Outputs: result/results_raw_<model_slug>.json
Usage:
  python -m eval.run_eval                              # default Gemini model
  python -m eval.run_eval --model ollama/llama3.2:latest
  python -m eval.run_eval --model gemini-3.1-flash-lite-preview
"""

import json
import time
import argparse
import multiprocessing as mp
from pathlib import Path

from tqdm import tqdm

from agent.orchestrator import DEFAULT_MODEL

DATASETS = [
    Path("datasets/dataset_hallucination.json"),
    Path("datasets/dataset_numerical_accuracy.json"),
]


def _output_path(model: str) -> Path:
    slug = model.replace("/", "_").replace(":", "_").replace(".", "_")
    return Path(f"result/results_raw_{slug}.json")


def load_questions():
    questions = []
    for path in DATASETS:
        data = json.loads(path.read_text(encoding="utf-8"))
        dataset_name = data["metadata"]["name"]
        for q in data["questions"]:
            q["_dataset"] = dataset_name
        questions.extend(data["questions"])
    return questions


TIMEOUT_SECONDS = 120


def _worker(result_queue: mp.Queue, question: str, model: str):
    """Runs in a child process so it can be hard-killed on timeout."""
    try:
        from agent.orchestrator import run
        result = run(question, save_to_memory=False, model=model)
        result_queue.put(("ok", result))
    except Exception as e:
        result_queue.put(("error", str(e)))


def _run_one(question: str, model: str) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(q, question, model))
    p.start()
    p.join(TIMEOUT_SECONDS)
    if p.is_alive():
        p.terminate()
        p.join(3)
        if p.is_alive():
            p.kill()
        raise TimeoutError(f"exceeded {TIMEOUT_SECONDS}s")
    if not q.empty():
        status, value = q.get()
        if status == "error":
            raise Exception(value)
        return value
    raise Exception("worker exited without result")


def run_eval(model: str = DEFAULT_MODEL, delay_seconds: float = 1.5, skip_ids: set = None):
    OUTPUT = _output_path(model)
    questions = load_questions()
    skip_ids = skip_ids or set()

    # Resume from checkpoint if exists
    results = []
    done_ids = set()
    if OUTPUT.exists():
        results = json.loads(OUTPUT.read_text(encoding="utf-8"))
        done_ids = {r["id"] for r in results}

    pending = [q for q in questions if q["id"] not in done_ids and q["id"] not in skip_ids]

    if skip_ids:
        print(f"Skipping: {sorted(skip_ids)}")

    print(f"Model:  {model}")
    print(f"Output: {OUTPUT}")
    if done_ids:
        print(f"Resuming: {len(done_ids)} done, {len(pending)} remaining")

    bar = tqdm(
        total=len(questions),
        initial=len(done_ids),
        ncols=80,
        bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}, {rate_fmt}]",
        unit="q",
    )

    errors = sum(1 for r in results if r.get("error"))
    tool_users = sum(1 for r in results if r.get("tool_call_count", 0) > 0)

    for q in pending:
        qid = q["id"]
        bar.set_description(f"{qid}")

        try:
            result = _run_one(q["question"], model)
            tc = result["tool_call_count"]
            if tc > 0:
                tool_users += 1
            entry = {
                "id":              qid,
                "dataset":         q["_dataset"],
                "category":        q.get("category") or q.get("task", ""),
                "difficulty":      q["difficulty"],
                "question":        q["question"],
                "required_fields": q["required_fields"],
                "ground_truth":    q["ground_truth"],
                "agent_answer":    result["answer"],
                "tool_calls":      result["tool_calls"],
                "tool_call_count": tc,
                "agent_trace":     result.get("agent_trace", []),
                "error":           None,
            }
            bar.set_postfix(tools=f"{tool_users}/{len(results)+1}", err=errors)
        except TimeoutError:
            errors += 1
            entry = {
                "id":              qid,
                "dataset":         q["_dataset"],
                "category":        q.get("category") or q.get("task", ""),
                "difficulty":      q["difficulty"],
                "question":        q["question"],
                "required_fields": q["required_fields"],
                "ground_truth":    q["ground_truth"],
                "agent_answer":    "",
                "tool_calls":      [],
                "tool_call_count": 0,
                "agent_trace":     [],
                "error":           f"TimeoutError: exceeded {TIMEOUT_SECONDS}s",
            }
            bar.set_postfix(tools=f"{tool_users}/{len(results)+1}", err=errors)
        except Exception as e:
            errors += 1
            entry = {
                "id":              qid,
                "dataset":         q["_dataset"],
                "category":        q.get("category") or q.get("task", ""),
                "difficulty":      q["difficulty"],
                "question":        q["question"],
                "required_fields": q["required_fields"],
                "ground_truth":    q["ground_truth"],
                "agent_answer":    "",
                "tool_calls":      [],
                "tool_call_count": 0,
                "agent_trace":     [],
                "error":           str(e),
            }
            bar.set_postfix(tools=f"{tool_users}/{len(results)+1}", err=errors)

        results.append(entry)
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        bar.update(1)
        time.sleep(delay_seconds)

    bar.close()
    total = len(results)
    print(f"\nDone. {total} questions | errors: {errors} | used tools: {tool_users}/{total} ({100*tool_users/total:.0f}%)")
    print(f"Saved → {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help='Model ID. Use "ollama/<name>" for local Ollama models.')
    parser.add_argument("--delay", type=float, default=1.5,
                        help="Seconds between questions (default 1.5)")
    parser.add_argument("--skip", default="",
                        help="Comma-separated question IDs to skip, e.g. N14,N15")
    args = parser.parse_args()
    skip_ids = {s.strip() for s in args.skip.split(",") if s.strip()}
    run_eval(model=args.model, delay_seconds=args.delay, skip_ids=skip_ids)
