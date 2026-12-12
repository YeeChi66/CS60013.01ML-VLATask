"""Summarise agent runs: one row per (setting, task) from <root>/*/episodes.csv.

Columns: success count and Wilson 95% interval, grasp rate, place-given-grasp,
mean regrasps, planner/oracle label agreement, VLM latency. When the root holds
S1_v3_flat, each other v3 setting is compared to it with a two-sided Fisher
exact test per task. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2x2 table [[a, b], [c, d]]; rows = settings, cols = success / failure."""
    row1, row2, col1, n = a + b, c + d, a + c, a + b + c + d

    def prob(x: int) -> float:
        return math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(n, col1)

    observed = prob(a)
    lo, hi = max(0, col1 - row2), min(row1, col1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= observed * (1 + 1e-9)))


def as_bool(value: str) -> bool:
    return str(value).strip().lower() == "true"


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(as_bool(r["success"]) for r in rows)
    grasped = sum(as_bool(r["ever_grasped"]) for r in rows)
    lo, hi = wilson(k, n)
    return {
        "episodes": n,
        "successes": k,
        "success_rate": round(100 * k / n, 1) if n else None,
        "ci95": f"{100 * lo:.0f}-{100 * hi:.0f}",
        "ever_grasped": grasped,
        "place_given_grasp": f"{k}/{grasped}" if grasped else "0/0",
        "regrasps_mean": mean(as_float(r.get("regrasps")) for r in rows),
        "label_agreement_mean": mean(as_float(r.get("label_agreement")) for r in rows),
        "vlm_latency_mean": mean(as_float(r.get("vlm_latency_mean")) for r in rows),
        "exceptions": sum(bool(r.get("exception")) for r in rows),
    }


def fmt(value, digits=2):
    return "" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", default="S1_v3_flat")
    args = parser.parse_args()

    grouped: dict[tuple[str, str], list[dict]] = {}
    notes: dict[str, str] = {}
    for csv_path in sorted(args.root.glob("*/episodes.csv")):
        setting = csv_path.parent.name
        note = csv_path.parent / "instruction.txt"
        notes[setting] = note.read_text(encoding="utf-8").strip() if note.exists() else ""
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                grouped.setdefault((setting, row["task"]), []).append(row)

    table = []
    for (setting, task), rows in grouped.items():
        item = {"setting": setting, "task": task, "model": rows[0]["model"], "planner": rows[0]["planner"],
                "instruction": notes[setting]}
        item.update(summarise(rows))
        table.append(item)

    ref = {t["task"]: t for t in table if t["setting"] == args.reference}
    for item in table:
        r = ref.get(item["task"])
        if r and item["setting"] != args.reference:
            item["delta_pp_vs_ref"] = round(item["success_rate"] - r["success_rate"], 1)
            item["fisher_p_vs_ref"] = round(fisher_two_sided(
                item["successes"], item["episodes"] - item["successes"],
                r["successes"], r["episodes"] - r["successes"]), 3)

    if not table:
        raise SystemExit(f"no */episodes.csv under {args.root}")
    fields = list(dict.fromkeys(k for item in table for k in item))
    with (args.root / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    (args.root / "results.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    head = ["setting", "task", "instruction", "succ", "rate%", "95% CI", "grasped", "place/grasp",
            "regrasps", "agree", "vlm s", "Δpp", "p"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for t in table:
        lines.append("| " + " | ".join([
            t["setting"], t["task"].replace("widowx_", ""), t["instruction"],
            f"{t['successes']}/{t['episodes']}", fmt(t["success_rate"], 1), t["ci95"],
            f"{t['ever_grasped']}/{t['episodes']}", t["place_given_grasp"], fmt(t["regrasps_mean"]),
            fmt(t["label_agreement_mean"]), fmt(t["vlm_latency_mean"]),
            fmt(t.get("delta_pp_vs_ref"), 1), fmt(t.get("fisher_p_vs_ref"), 3),
        ]) + " |")
    (args.root / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
