"""Phase 5: one table for several pick runs, with 95% confidence intervals and failure causes.

    python scripts/09_eval_summary.py results_phase5/*_seed2

For each run folder (written by 06_pick_bin.py) it reports:
  grasp success  = successful picks / attempts, with a Wilson 95% interval
  bin clearance  = mean over bins of (picked / parts in bin), with a bootstrap 95% interval
  failed attempts by cause (empty gripper, slipped, IK failed) and which planner made them
  wrong-class picks (the detector named a different part than the one lifted)
  parts left in the bin at the end, by why: hidden, never detected, detected but not picked
Writes phase5_summary.csv and phase5_summary.md next to the first run folder.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def boot_mean(x, n=5000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load(run):
    run = Path(run)
    s = json.loads((run / "summary.json").read_text())
    rows = list(csv.DictReader(open(run / "attempts.csv")))
    return s, rows


def main():
    runs = [Path(p) for p in sys.argv[1:] if (Path(p) / "summary.json").exists()]
    if not runs:
        sys.exit("give one or more run folders that contain summary.json")
    table = []
    for run in runs:
        s, rows = load(run)
        eps = s["per_episode"]
        tries = [r for r in rows if r["pred_cls"] != ""]
        k = sum(int(r["success"]) for r in tries)
        g, glo, ghi = wilson(k, len(tries))
        clear = [e["successes"] / e["parts_in_bin"] for e in eps if e["parts_in_bin"]]
        c, clo, chi = boot_mean(clear)
        fails = Counter(f"{r['reason']}" for r in tries if r["success"] == "0")
        by_src = Counter(r.get("source", "") for r in tries if r["success"] == "0")
        wrong = sum(1 for r in tries if r["success"] == "1" and r["true_cls"] and r["pred_cls"] != r["true_cls"])
        rejects = Counter()
        for r in rows:
            if r["reason"].startswith(("shake:", "no_grasp_found:")):
                rejects.update(x for x in r["reason"].split(":", 1)[1].split("+") if x)
        stops = Counter(e.get("stop", "?") for e in eps)
        table.append({
            "run": run.name,
            "detector": s["detector"], "planner": s.get("planner", "heuristic"),
            "bins": len(eps), "parts": sum(e["parts_in_bin"] for e in eps),
            "attempts": len(tries), "picks": k,
            "grasp_success": round(g, 3), "grasp_ci": f"{glo:.3f}-{ghi:.3f}",
            "clearance": round(c, 3), "clearance_ci": f"{clo:.3f}-{chi:.3f}",
            "fail_empty_gripper": fails.get("empty_gripper", 0), "fail_slipped": fails.get("slipped", 0),
            "fail_ik": fails.get("ik_failed", 0),
            "fails_by_planner": " ".join(f"{k_}:{v}" for k_, v in sorted(by_src.items()) if k_),
            "wrong_class_picks": wrong,
            "left_hidden": sum(e.get("left_hidden", 0) for e in eps),
            "left_undetected": sum(e.get("left_undetected", 0) for e in eps),
            "left_detected": sum(e.get("left_detected", 0) for e in eps),
            "left_outside_bin": sum(e["parts_in_bin"] - e["successes"] - e["remaining"] for e in eps),
            "bins_emptied": stops.get("bin_empty", 0),
            "top_rejections": " ".join(f"{k_}:{v}" for k_, v in rejects.most_common(4)),
        })

    out = runs[0].parent
    with open(out / "phase5_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    md = ["| Run | Bins | Grasp success (95% CI) | Clearance (95% CI) | Bins emptied |",
          "| --- | --- | --- | --- | --- |"]
    for t in table:
        md.append(f"| {t['detector']} + {t['planner']} | {t['bins']} | {t['grasp_success']:.1%} ({t['grasp_ci']}) "
                  f"| {t['clearance']:.1%} ({t['clearance_ci']}) | {t['bins_emptied']} |")
    md += ["", "| Run | Empty gripper | Slipped | IK failed | Fails by planner | Wrong class | Left: hidden / undetected / detected / knocked out |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for t in table:
        md.append(f"| {t['detector']} + {t['planner']} | {t['fail_empty_gripper']} | {t['fail_slipped']} | {t['fail_ik']} "
                  f"| {t['fails_by_planner']} | {t['wrong_class_picks']} | {t['left_hidden']} / {t['left_undetected']} / "
                  f"{t['left_detected']} / {t['left_outside_bin']} |")
    # paired comparison: with per-bin seeds (06_pick_bin.py since 11 Dec), bin k holds the same parts
    # in every run, so compare clearance bin by bin instead of run averages
    clear = {}
    for run in runs:
        s, _ = load(run)
        clear[(s["detector"], s.get("planner", "heuristic"))] = (
            [e["parts_in_bin"] for e in s["per_episode"]],
            np.array([e["successes"] / e["parts_in_bin"] if e["parts_in_bin"] else 0 for e in s["per_episode"]]))
    pairs = [(("gt", "heuristic"), ("gt", "pose")), (("yolo", "heuristic"), ("yolo", "pose")),
             (("gt", "pose"), ("gt", "pose_gt")), (("gt", "heuristic"), ("yolo", "heuristic")), (("gt", "pose"), ("yolo", "pose"))]
    md += ["", "| Paired clearance difference (per bin) | Mean (95% CI) | Bins better / same / worse |", "| --- | --- | --- |"]
    for a_, b_ in pairs:
        if a_ in clear and b_ in clear and clear[a_][0] == clear[b_][0]:
            dlt = clear[b_][1] - clear[a_][1]
            m_, lo, hi = boot_mean(dlt)
            md.append(f"| {b_[0]} + {b_[1]} minus {a_[0]} + {a_[1]} | {m_:+.1%} ({lo:+.1%} to {hi:+.1%}) "
                      f"| {int((dlt > 0).sum())} / {int((dlt == 0).sum())} / {int((dlt < 0).sum())} |")
    (out / "phase5_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten {out / 'phase5_summary.csv'} and phase5_summary.md")


if __name__ == "__main__":
    main()
