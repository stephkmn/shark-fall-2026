#!/usr/bin/env python3
"""Plot apparent shark length (px) grouped by flight date.

Reads audit/clip_scores.csv and pulls the flight date out of the filename
column, which for the field clips looks like "Copy of YYYYMMDD_Name.mp4".
Bench clips (test_new_*, Tracking_example_*, ...) carry no date and are
skipped -- they are also the only clips shot at 1920 px wide, so excluding
them keeps the pixel comparison honest.
"""

import csv
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "audit" / "clip_scores.csv"
OUT = ROOT / "figures" / "length_by_date.png"

DATE_RE = re.compile(r"(\d{8})")


def load(path):
    """Return {date: [(filename, shark_len_px), ...]} plus the skipped rows."""
    by_date = defaultdict(list)
    skipped = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("filename") or "").strip()
            raw_len = (row.get("shark_len_px") or "").strip()
            m = DATE_RE.search(name)
            if not m or not raw_len:
                skipped.append(name)
                continue
            by_date[m.group(1)].append((name, float(raw_len)))
    return by_date, skipped


def fmt_date(yyyymmdd):
    return datetime.strptime(yyyymmdd, "%Y%m%d").strftime("%b %d")


def main():
    if not SRC.exists():
        sys.exit(f"missing input: {SRC}")

    by_date, skipped = load(SRC)
    if not by_date:
        sys.exit("no dated clips found in {}".format(SRC))

    dates = sorted(by_date)
    stats = []
    for d in dates:
        lens = [v for _, v in by_date[d]]
        lo, hi = min(lens), max(lens)
        stats.append({
            "date": d,
            "label": fmt_date(d),
            "n": len(lens),
            "min": lo,
            "max": hi,
            "ratio": hi / lo if lo else float("nan"),
        })

    # ---- table to stdout ----
    print(f"Apparent shark length by flight date  ({SRC.relative_to(ROOT)})")
    print(f"{'date':<10} {'n':>3} {'min_px':>8} {'max_px':>8} {'ratio':>7}")
    print("-" * 40)
    for s in stats:
        print(f"{s['label']:<10} {s['n']:>3} {s['min']:>8.1f} "
              f"{s['max']:>8.1f} {s['ratio']:>7.2f}")
    print("-" * 40)
    print(f"{len(skipped)} row(s) skipped (no YYYYMMDD in filename or no length)")

    # ---- grouped bars ----
    x = np.arange(len(stats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b_min = ax.bar(x - w / 2, [s["min"] for s in stats], w,
                   label="min", color="#4C72B0")
    b_max = ax.bar(x + w / 2, [s["max"] for s in stats], w,
                   label="max", color="#DD8452")
    for bars in (b_min, b_max):
        ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s['label']}\n(n={s['n']})" for s in stats])
    ax.set_xlabel("flight date")
    ax.set_ylabel("apparent shark length (px)")
    ax.set_title("Apparent shark length by flight date")
    ax.legend(title="per-date extreme", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(s["max"] for s in stats) * 1.22)

    # ---- annotation, built from the data so it cannot drift ----
    lut = {s["date"]: s for s in stats}
    bits = []
    aug = lut.get("20210812")
    if aug:
        clustered = [v for _, v in by_date["20210812"] if v >= 200]
        bits.append(
            f"Aug 12: {aug['n']} clips, {aug['min']:.0f}-{aug['max']:.0f} px "
            f"({len(clustered)} of them cluster tightly at "
            f"{min(clustered):.0f}-{max(clustered):.0f} px)"
        )
    sep = lut.get("20210910")
    if sep:
        bits.append(
            f"Sep 10: {sep['n']} clips in a single session span "
            f"{sep['min']:.0f}-{sep['max']:.0f} px ({sep['ratio']:.1f}x)"
        )
    if bits:
        ax.text(0.5, -0.22, "   |   ".join(bits), transform=ax.transAxes,
                ha="center", va="top", fontsize=8.5, color="#444")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
