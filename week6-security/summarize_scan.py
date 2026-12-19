#!/usr/bin/env python3
"""Summarize trivy results: vulnerability counts by severity per image, split by
OS packages vs language packages, how many have a fixed version, and the top items."""
import json, sys, collections
from pathlib import Path
d = Path(sys.argv[1])
SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNKNOWN"]
summary = {}
for f in sorted(d.glob("*.vuln.json")):
    name = f.name.split(".")[0]
    r = json.loads(f.read_text())
    sbom = json.loads((d / f"{name}.cdx.json").read_text())
    comps = len(sbom.get("components", []))
    rows, by = [], collections.Counter()
    fixable = collections.Counter()
    for res in r.get("Results", []):
        for v in res.get("Vulnerabilities") or []:
            s = v.get("Severity", "UNKNOWN")
            by[(res.get("Class"), s)] += 1
            if v.get("FixedVersion"): fixable[s] += 1
            rows.append((SEV.index(s), v["VulnerabilityID"], v["PkgName"], v.get("InstalledVersion"), v.get("FixedVersion") or "-", res.get("Target")))
    tot = collections.Counter()
    for (c, s), n in by.items(): tot[s] += n
    summary[name] = {"os": r.get("Metadata", {}).get("OS", {}), "components": comps,
                     "total": {s: tot[s] for s in SEV}, "fixable": {s: fixable[s] for s in SEV},
                     "by_class": {f"{c}/{s}": n for (c, s), n in sorted(by.items())}}
    print(f"\n== {name}  ({comps} components, OS {summary[name]['os']})")
    print("   total  ", {s: tot[s] for s in SEV[:4]}, " fixable", {s: fixable[s] for s in SEV[:3]})
    print("   classes", summary[name]["by_class"])
    for row in sorted(set(rows))[:6]:
        print("   ", SEV[row[0]][:4], row[1], row[2], row[3], "->", row[4], "|", (row[5] or "")[:60])
(d / "summary.json").write_text(json.dumps(summary, indent=1))
