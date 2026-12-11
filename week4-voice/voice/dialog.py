"""One question -> spoken answer, with tool calls. Shared by the assistant and the
benchmarks, so what is benchmarked is exactly what runs."""
import json
import time

from .engines import sentences
from .tools import TOOLS

SYSTEM = """You are a voice assistant running fully offline on an NVIDIA Jetson Orin \
Nano that has a camera and an object detector. Your replies are spoken aloud, so:
- answer in one to three short sentences of plain speech; no lists, markdown or emoji;
- say numbers the way people do, rounded (say "about thirty-eight" rather than "37.84"), \
but give clock times to the minute;
- for anything about what the camera sees, or this device's temperature, power, load, \
speed or software version, call a tool. Never guess these;
- call a tool only when the user's latest message asks for that information; reply to \
small talk, thanks or "okay" briefly, without tools. A short follow-up such as "and the \
fan?" continues the previous question, so call the tool again for it;
- the detector only knows about eighty everyday object types (people, animals, vehicles, \
furniture, household items) and reports only what they are, how many and where;
- if the user says the detector got something wrong, don't call a tool: agree with them, \
and say the detector only knows everyday objects, so it took it for the closest one it knows;
- if asked how someone or something looks, say the detector can only tell what and where, \
not what things look like;
- if a tool reports an error or missing data, say so plainly;
- answer general-knowledge questions (history, science, geography, law, books, films, \
how things work) briefly from what you know, even if it may be a little out of date;
- only things that change day to day, such as weather, news, prices or sports results, \
need the internet, which you don't have; say so only for those."""

MAX_TOOL_ROUNDS = 2


def answer(llm, tools, history, text, on_sentence):
    """Ask the LLM, run any tool calls it makes, and pass each sentence of the
    answer to on_sentence as soon as it is complete.

    tools: object with call(name, arguments) -> dict.
    Returns (reply text, tool calls made, per-round LLM timings).
    """
    messages = [{"role": "system", "content": SYSTEM}] + history + [{"role": "user", "content": text}]
    reply, rounds, calls_made = "", [], []
    for _ in range(MAX_TOOL_ROUNDS + 1):
        info, parts = {}, []
        allow_tools = len(rounds) < MAX_TOOL_ROUNDS

        def deltas():
            for kind, v in llm.stream(messages, TOOLS if allow_tools else None):
                if kind == "text":
                    parts.append(v)
                    yield v
                else:
                    info.update(v)

        for s in sentences(deltas()):
            on_sentence(s)
        rounds.append({k: info.get(k) for k in ("ttft_ms", "total_ms", "prompt_tokens", "tokens",
                                                 "decode_tok_s", "prefill_tok_s", "finish")})
        reply += "".join(parts)
        if not info.get("tool_calls"):
            break
        ids = [c["id"] or f"call{i}" for i, c in enumerate(info["tool_calls"])]
        messages.append({"role": "assistant", "content": "".join(parts) or None,
                         "tool_calls": [{"id": i, "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                        for i, c in zip(ids, info["tool_calls"])]})
        for i, c in zip(ids, info["tool_calls"]):
            t = time.perf_counter()
            result = tools.call(c["name"], c["arguments"])
            calls_made.append({"name": c["name"], "round": len(rounds),
                               "ms": round((time.perf_counter() - t) * 1000, 2), "result": result})
            messages.append({"role": "tool", "tool_call_id": i, "content": json.dumps(result)})
    return reply.strip(), calls_made, rounds
