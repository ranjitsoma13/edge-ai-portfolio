#!/usr/bin/env python3
"""Score one LLM (served by llama-server) on the assistant's job.

For every question in questions.json, runs the same dialog code as the assistant,
against fixed fake detector data, and records:
  - tool choice: did the first round call the expected tool (or none)?
  - grounded answer: does the reply contain an expected fact from the tool data?
  - speakable: no markdown/lists/emoji, at most ~3 sentences;
  - latency: time to first sentence, total time, tokens, decode speed.
Each question is asked with an empty history, --repeats times (temperature 0.3).
"""
import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice.dialog import answer  # noqa: E402
from voice.engines import LLM  # noqa: E402
from voice.tools import EdgeState  # noqa: E402


class FakeEdge:
    """Fixed tool results, so every model answers from the same facts."""
    SCENE = {"objects": [
        {"what": "person", "count": 2, "where": "left", "confidence": 0.91},
        {"what": "laptop", "count": 1, "where": "centre", "confidence": 0.88},
        {"what": "cup", "count": 1, "where": "right", "confidence": 0.74}]}
    STATUS = {"temperature_c": 52.4, "power_w": 11.6, "cpu_load_pct": 23.0, "gpu_load_pct": 63.0,
              "ram_used_mb": 5120, "detector_fps": 91.3, "detector_version": "1.4.0",
              "model_version": "yolo11n-fp16-1", "installed_release": 11,
              "update_in_progress": False, "failed_releases": 3}
    TIME = EdgeState.get_time(datetime(2026, 12, 8, 14, 35))

    def call(self, name, arguments="{}"):
        return {"get_scene": self.SCENE, "get_device_status": self.STATUS,
                "get_time": self.TIME}.get(name, {"error": f"unknown tool {name}"})


def is_grounded(reply, q):
    """The reply states an expected fact (any of q["expect"]) and none of q["avoid"]."""
    low = reply.lower()
    return (not q["expect"] or any(e.lower() in low for e in q["expect"])) and \
        not any(a.lower() in low for a in q.get("avoid", []))


def speakable_ok(text):
    if re.search(r"(^|\n)\s*([-*•]|\d+\.)\s|[*#`]|\|", text):
        return False
    if re.search(r"[\U0001F300-\U0001FAFF☀-➿]", text):
        return False
    return len(re.findall(r"[.!?](\s|$)", text)) <= 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    ap.add_argument("--name", required=True, help="label for the results")
    ap.add_argument("--questions", default=str(Path(__file__).parent / "questions.json"))
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default="results/llm")
    args = ap.parse_args()

    qs = json.loads(Path(args.questions).read_text())["questions"]
    llm = LLM(args.url, max_tokens=200)
    edge = FakeEdge()
    # warm up (first request compiles CUDA graphs, fills caches)
    answer(llm, edge, [], "Hello.", lambda s: None)

    rows = []
    for rep in range(args.repeats):
        for q in qs:
            first = {}
            t0 = time.perf_counter()

            def on_sentence(s):
                first.setdefault("t", time.perf_counter())

            reply, calls, rounds = answer(llm, edge, [], q["q"], on_sentence)
            total = (time.perf_counter() - t0) * 1000
            first_tool = calls[0]["name"] if calls and calls[0]["round"] == 1 else None
            grounded = is_grounded(reply, q)
            rows.append({
                "rep": rep, "q": q["q"], "expected_tool": q["tool"], "first_tool": first_tool,
                "tools": [c["name"] for c in calls], "tool_ok": first_tool == q["tool"],
                "grounded": grounded, "speakable": speakable_ok(reply) and bool(reply),
                "reply": reply, "rounds": rounds,
                "first_sentence_ms": round((first["t"] - t0) * 1000, 1) if first else None,
                "total_ms": round(total, 1),
                "tokens": sum(r["tokens"] or 0 for r in rounds),
                "decode_tok_s": statistics.median([r["decode_tok_s"] for r in rounds if r["decode_tok_s"]] or [0]),
            })
            r = rows[-1]
            print(f"{'ok ' if r['tool_ok'] else 'TOOL'} {'ok ' if r['grounded'] else 'FACT'} "
                  f"{r['first_sentence_ms'] or 0:6.0f} ms  {q['q']!r} -> {first_tool} | {reply[:90]!r}",
                  flush=True)

    def pct(k, sub=rows):
        return round(100 * sum(r[k] for r in sub) / len(sub), 1) if sub else None

    tool_q = [r for r in rows if r["expected_tool"]]
    chat_q = [r for r in rows if not r["expected_tool"]]
    fs = [r["first_sentence_ms"] for r in rows if r["first_sentence_ms"]]
    summary = {
        "model": args.name, "questions": len(qs), "repeats": args.repeats,
        "tool_choice_pct": pct("tool_ok"),
        "tool_choice_needs_tool_pct": pct("tool_ok", tool_q),
        "no_tool_when_not_needed_pct": pct("tool_ok", chat_q),
        "grounded_pct": pct("grounded"),
        "speakable_pct": pct("speakable"),
        "first_sentence_ms_median": round(statistics.median(fs)),
        "first_sentence_ms_p90": round(sorted(fs)[int(0.9 * (len(fs) - 1))]),
        "first_sentence_ms_tool_median": round(statistics.median(
            [r["first_sentence_ms"] for r in tool_q if r["first_sentence_ms"]] or [0])),
        "first_sentence_ms_chat_median": round(statistics.median(
            [r["first_sentence_ms"] for r in chat_q if r["first_sentence_ms"]] or [0])),
        "total_ms_median": round(statistics.median(r["total_ms"] for r in rows)),
        "decode_tok_s_median": round(statistics.median(r["decode_tok_s"] for r in rows if r["decode_tok_s"]), 1),
        "reply_tokens_median": statistics.median(r["tokens"] for r in rows),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"{args.name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
