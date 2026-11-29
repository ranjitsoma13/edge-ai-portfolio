#!/usr/bin/env python3
"""Summarise overhead.sh runs into overhead.md and overhead.json."""
import json
import statistics as st
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "overhead_runs")
conds = ["baseline", "stack", "full"]
keys = ["fps", "fps_window_min", "power_w", "cpu_load_pct", "gpu_load_pct", "ram_used_mb", "tj_temp_c"]
runs = {c: [json.loads(p.read_text()) for p in sorted(d.glob(f"{c}_*.json"))] for c in conds}


def ms(xs):
    xs = [x for x in xs if x is not None]
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


res = {c: {k: ms([r[k] for r in runs[c]]) for k in keys} | {"n": len(runs[c])} for c in conds}

mem, cpu = {}, {}
for p in sorted(d.glob("docker_stats_*.jsonl")):
    for line in p.read_text().splitlines():
        s = json.loads(line)
        name = s["Name"].removeprefix("edge-monitoring-").rsplit("-", 1)[0]
        used = s["MemUsage"].split("/")[0].strip()
        mib = float(used[:-3]) * {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024}[used[-3:]]
        mem.setdefault(name, []).append(mib)
        cpu.setdefault(name, []).append(float(s["CPUPerc"].rstrip("%")))
containers = {n: {"mem_mib": st.mean(mem[n]), "cpu_pct": st.mean(cpu[n])} for n in mem}

samples = []
for p in sorted(d.glob("prom_samples_*.json")):
    r = json.loads(p.read_text()).get("data", {}).get("result", [])
    samples.append(sum(int(x["value"][1]) for x in r))

base = res["baseline"]["fps"][0]
fmt = lambda m, s, f="{:.1f}": "–" if m is None else (f.format(m) + " ± " + f.format(s))
lines = [
    f"# Monitoring overhead ({res['baseline']['n']} repeats per condition)", "",
    (d / "info.txt").read_text().strip() if (d / "info.txt").exists() else "", "",
    "| Condition | FPS | vs. baseline | Slowest 1 s window | Board power (W) | CPU load (%) | RAM used (MB) |",
    "|---|---|---|---|---|---|---|",
]
for c, label in zip(conds, ["Baseline (no stack, no publishing)", "Stack running, not publishing", "Stack running + publishing"]):
    r = res[c]
    rel = "–" if base is None or r["fps"][0] is None else f"{(r['fps'][0] / base - 1) * 100:+.1f}%"
    lines.append(f"| {label} | {fmt(*r['fps'])} | {rel} | {fmt(*r['fps_window_min'])} | {fmt(*r['power_w'], '{:.2f}')} "
                 f"| {fmt(*r['cpu_load_pct'])} | {fmt(*r['ram_used_mb'], '{:.0f}')} |")
lines += ["", "Containers during the publishing runs (mean of snapshots):", "", "| Container | Memory (MiB) | CPU (% of one core) |", "|---|---|---|"]
lines += [f"| {n} | {v['mem_mib']:.0f} | {v['cpu_pct']:.1f} |" for n, v in sorted(containers.items())]
if samples:
    lines += ["", f"Prometheus stored {', '.join(map(str, samples))} `detector_fps` samples per run "
                  f"(a 2 s scrape interval over a 60 s run gives about 30)."]
Path("overhead.md").write_text("\n".join(lines) + "\n")
Path("overhead.json").write_text(json.dumps({"conditions": res, "containers": containers, "prometheus_samples": samples, "runs": runs}, indent=2))
print("\n".join(lines))
