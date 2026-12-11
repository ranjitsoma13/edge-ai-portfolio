#!/usr/bin/env python3
"""Print a table of the LLM results (results/llm) and every failed question."""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_bench import is_grounded  # noqa: E402

R = Path(__file__).resolve().parent.parent / "results/llm"
QS = {q["q"]: q for q in json.loads((Path(__file__).parent / "questions.json").read_text())["questions"]}


def load(m):
    """Rows, regraded against the current questions.json (so a fixed expectation
    doesn't need a rerun)."""
    rows = [json.loads(line) for line in (R / f"{m}.jsonl").read_text().splitlines()]
    for r in rows:
        r["grounded"] = is_grounded(r["reply"], QS[r["q"]])
    return rows
models = sys.argv[1:] or sorted(p.name[:-len(".summary.json")] for p in R.glob("*.summary.json"))

print(f"{'model':38s} {'mem MB':>7s} {'pp512':>6s} {'tg128':>6s} {'tool%':>6s} {'grnd%':>6s} "
      f"{'1st ms':>7s} {'1st tool':>8s} {'1st chat':>8s} {'total':>6s} {'r1 ttft':>7s} {'r2 ttft':>7s} {'prompt':>6s}")
for m in models:
    s = json.loads((R / f"{m}.summary.json").read_text())
    mem = json.loads((R / f"{m}.memory.json").read_text()) if (R / f"{m}.memory.json").exists() else {}
    b = json.loads((R / f"{m}.llama-bench.json").read_text()) if (R / f"{m}.llama-bench.json").exists() else []
    pp = next((x["avg_ts"] for x in b if x["n_prompt"] > 0), 0)
    tg = next((x["avg_ts"] for x in b if x["n_gen"] > 0), 0)
    rows = load(m)
    s["grounded_pct"] = round(100 * sum(r["grounded"] for r in rows) / len(rows), 1)
    t = [r for r in rows if r["expected_tool"]]
    r1s = [x["rounds"][0]["ttft_ms"] for x in t if x["rounds"] and x["rounds"][0]["ttft_ms"]]
    if not r1s:
        continue  # a partial run (e.g. only no-tool questions)
    r1 = statistics.median(r1s)
    r2 = [x["rounds"][1]["ttft_ms"] for x in t if len(x["rounds"]) > 1 and x["rounds"][1]["ttft_ms"]]
    print(f"{m[:38]:38s} {mem.get('mem_available_drop_mb', 0):7d} {pp:6.0f} {tg:6.1f} "
          f"{s['tool_choice_pct']:6.1f} {s['grounded_pct']:6.1f} {s['first_sentence_ms_median']:7d} "
          f"{s['first_sentence_ms_tool_median']:8d} {s['first_sentence_ms_chat_median']:8d} {s['total_ms_median']:6d} "
          f"{r1:7.0f} {statistics.median(r2) if r2 else 0:7.0f} {t[0]['rounds'][0]['prompt_tokens'] or 0:6d}")
for m in models:
    rows = load(m)
    bad = [r for r in rows if not r["tool_ok"] or not r["grounded"] or not r["speakable"]]
    print(f"\n== {m}: {len(bad)} of {len(rows)} answers with a problem")
    for r in bad:
        flags = ",".join(f for f, ok in (("tool", r["tool_ok"]), ("fact", r["grounded"]),
                                         ("speak", r["speakable"])) if not ok)
        print(f"  [{flags}] {r['q']} | want {r['expected_tool']} got {r['tools']} | {r['reply'][:100]}")
