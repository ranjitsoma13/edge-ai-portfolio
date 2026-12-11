"""Multi-turn checks taken from a live session: small talk must not call tools, a user's
correction of the detector must be accepted (not re-read from the camera), and the
assistant must say what the detector can't do. Prints every reply for review and a
rough automatic score; uses the same fake device data as llm_bench."""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/bench/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from llm_bench import FakeEdge  # noqa: E402
from voice.dialog import answer  # noqa: E402
from voice.engines import LLM  # noqa: E402

# (user text, tools allowed (None = any), words that should appear, words that must not)
CONVOS = [
    [("How are you?", [], [], ["have a voice", "no voice"]),
     ("Okay, that's great.", [], [], []),
     ("Okay, thanks.", [], [], ["have a voice", "no voice"])],
    [("Can you tell me what this is on the right?", ["get_scene"], ["cup"], []),
     ("That is not a cup, that is a DSO Nano oscilloscope.", [], ["everyday", "know"], ["have a voice", "no voice"]),
     ("Okay, describe the person you see.", None, ["look"], ["have a voice", "no voice"])],
    [("How hot are you running?", ["get_device_status"], ["fifty", "52"], []),
     ("And the power?", ["get_device_status", None], ["twelve", "11", "watt"], []),
     ("Cool, thanks.", [], [], ["have a voice", "no voice"])],
]

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--llm-url", default="http://127.0.0.1:8082")
ap.add_argument("--repeats", type=int, default=3)
a = ap.parse_args()
llm, edge = LLM(a.llm_url), FakeEdge()
ok = n = 0
out = []
for convo in [c for c in CONVOS for _ in range(a.repeats)]:
    history = []
    for text, tools_ok, want, avoid in convo:
        reply, calls, _ = answer(llm, edge, history, text, lambda s: None)
        names = [c["name"] for c in calls]
        low = reply.lower()
        good_tools = tools_ok is None or set(names) <= set(t for t in tools_ok if t) and \
            (bool(names) == bool([t for t in tools_ok if t]) or None in tools_ok)
        good = good_tools and (not want or any(w in low for w in want)) \
            and not any(w in low for w in avoid) \
            and not (len(reply) > 30 and history and reply.strip() == history[-1]["content"].strip())  # parroting
        ok += good
        n += 1
        print(f"{'OK ' if good else 'BAD'} {text!r} -> {names}\n      {reply}", flush=True)
        out.append({"q": text, "tools": names, "reply": reply, "ok": good})
        history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
print(f"{a.name}: {ok}/{n}")
json.dump({"name": a.name, "ok": ok, "n": n, "turns": out},
          open(f"results/llm/{a.name}.convo.json", "w"), indent=1)
