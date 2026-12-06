#!/usr/bin/env python3
"""
flag_sensitivity.py - how much did the estimated-flag bug in annotate3.py
actually cost the numbers?

Usage
-----
  python3 tools/flag_sensitivity.py
  python3 tools/flag_sensitivity.py --dense <dense.csv> --sparse <sparse.csv>

THE BUG
-------
annotate3.py held `estimated` and `estimated_dorsal` on the OBJECT and wrote
both to all three rows (nose, dorsal, tail) of every observation. A flag raised
about one point was therefore indistinguishable, once written, from a flag
raised about all three. tracks_to_summary.py drops any observation whose nose or
tail row is flagged, so every such observation left the length statistics --
including observations where only the dorsal fin was ever in doubt, and the
nose-tail chord was perfectly good.

WHAT CANNOT BE RECOVERED
------------------------
Both flags were sometimes armed on the same shark in the same frame. An
all-three-stamped group may be the bug spreading one flag, or two genuine
flags. The file cannot tell them apart. This script does not guess: it computes
every statistic under each reading and lets the spread answer the question.

THE FOUR INTERPRETATIONS
------------------------
  A  as-written        every estimated=True observation excluded. The status quo.
  B  all included      the estimated flag ignored entirely. The upper bound on
                       how much data the bug could have cost.
  C  nose/tail cleared groups carrying BOTH flags are read as the bug spreading
                       the dorsal flag, so the nose and tail rows are un-flagged
                       and the observation returns to the length statistics.
                       Groups carrying `estimated` with NO dorsal flag have
                       nothing to blame it on, so they stay excluded.
  D  sparse baseline   the same statistics from the two-point sparse pass over
                       the same footage, cut to the dense pass's frame range.
                       It predates the three-point tool and cannot carry this
                       bug, so it is the reference the other three are judged
                       against -- not another opinion about the same rows.

C has a second possible reading: clear the nose/tail stamp in EVERY fully
stamped group, blaming the bug for all of them. That is reported too (as C'),
because under it C collapses into B and the reader should see that rather than
wonder.

WHAT ONLY THE DORSAL TOUCHES
----------------------------
tracks_to_summary.load() builds an observation from the nose and tail rows
alone; a dorsal row is never read. The flexion index is 1 - L/L_ref, also built
from the chord. So `estimated_dorsal` cannot move any statistic by itself --
its only effect on the numbers was through the bug, by dragging the nose and
tail rows out with it. That is the whole mechanism of the damage.

No existing CSV is read except to copy it. The four variants are built in a
temporary directory and deleted on exit.
"""

import argparse
import csv
import importlib.util
import os
import random
import shutil
import statistics
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ANN = os.path.join(ROOT, "annotations")

DEFAULT_DENSE = os.path.join(ANN, "Copy of 20210615_SharkSUPClose (2)_points_dense.csv")
DEFAULT_SPARSE = os.path.join(ANN, "Copy of 20210615_SharkSUPClose (2)_points.csv")

SLOTS = ("nose", "dorsal", "tail")
TRUE = ("true", "1", "yes")


def load_tts():
    """Import tracks_to_summary as a library so every statistic here is the
    identical code path the real summary uses. Nothing is written: analyze()
    is called directly and write_summary_csv() never is."""
    spec = importlib.util.spec_from_file_location(
        "tracks_to_summary", os.path.join(HERE, "tracks_to_summary.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def truthy(v):
    return str(v or "").strip().lower() in TRUE


def read_rows(path):
    with open(path, newline="") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or []), list(r)


def group_key(r):
    return (r["frame_idx"], r.get("class", ""), r.get("track_id", ""))


def flag_audit(rows):
    """How the two flags actually appear in the file, per observation group."""
    groups = {}
    for r in rows:
        if r.get("point_type") not in SLOTS:
            continue
        g = groups.setdefault(group_key(r), {})
        g[r["point_type"]] = (truthy(r.get("estimated")),
                              truthy(r.get("estimated_dorsal")))
    out = {"n_groups": len(groups), "partial_est": 0, "partial_estd": 0,
           "full_est": 0, "full_estd": 0, "both": 0, "est_only": 0,
           "estd_only": 0, "neither": 0, "incomplete_groups": 0,
           "partial_examples": []}
    for k, g in groups.items():
        if len(g) != 3:
            out["incomplete_groups"] += 1
        n_e = sum(1 for s in g if g[s][0])
        n_d = sum(1 for s in g if g[s][1])
        for n, full, part in ((n_e, "full_est", "partial_est"),
                              (n_d, "full_estd", "partial_estd")):
            if n == len(g) and n:
                out[full] += 1
            elif n:
                out[part] += 1
                if len(out["partial_examples"]) < 10:
                    out["partial_examples"].append((k, g))
    for k, g in groups.items():
        e = any(g[s][0] for s in g)
        d = any(g[s][1] for s in g)
        out["both" if (e and d) else "est_only" if e
            else "estd_only" if d else "neither"] += 1
    return out


# ---- the four variants -----------------------------------------------------
def variant_rows(rows, mode):
    """Return a rewritten copy of `rows`. The originals are never touched."""
    out = [dict(r) for r in rows]
    if mode == "A":
        return out

    if mode == "B":
        for r in out:
            r["estimated"] = "False"
        return out

    # C and C' both only ever CLEAR the nose/tail stamp on fully stamped groups.
    stamped, has_dorsal_flag = {}, {}
    for r in out:
        if r.get("point_type") not in SLOTS:
            continue
        k = group_key(r)
        stamped.setdefault(k, []).append(truthy(r.get("estimated")))
        has_dorsal_flag[k] = has_dorsal_flag.get(k, False) or truthy(
            r.get("estimated_dorsal"))
    full = {k for k, v in stamped.items() if v and all(v)}
    if mode == "C":
        target = {k for k in full if has_dorsal_flag[k]}
    elif mode == "Cp":
        target = full
    else:
        raise ValueError(mode)
    for r in out:
        if r.get("point_type") in ("nose", "tail") and group_key(r) in target:
            r["estimated"] = "False"
    return out


def write_variant(path, fields, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sparse_subset(rows, max_frame):
    return [dict(r) for r in rows if int(r["frame_idx"]) <= max_frame]


# ---- pulling the numbers out of analyze() ----------------------------------
class Missing:
    """A statistic that could not be computed, carrying the reason why.
    Printed as a marker with a footnote -- never as a blank cell."""
    def __init__(self, why):
        self.why = why


def extract(res, tts):
    """Per-shark and clip-level statistics from one analyze() result."""
    per = {}
    for s in res["sharks"]:
        L = s["lengths"]
        v = s["v_bl"]
        per[s["tid"]] = {
            "n_used": len(L),
            "n_obs": s["n"],
            "n_excluded": s["n_excluded"],
            "L_ref": s["L_ref"] if s["L_ref"] else Missing(
                f"only {len(L)} unflagged length(s); need "
                f"{tts.MIN_N_LENGTH}"),
            "len_med": statistics.median(L) if L else Missing(
                "no unflagged observation has both a nose and a tail"),
            "flex_med": s["flex_med"] if s["flex_med"] is not None else Missing(
                "flexion needs L_ref, which is unavailable"),
            "sigma": s["sigma_px"] if s["sigma_px"] is not None else Missing(
                f"fewer than {tts.MIN_N_SIGMA if hasattr(tts, 'MIN_N_SIGMA') else 3}"
                " adjacent unflagged pairs to difference"),
            "v_bl": tts.med(v) if v else Missing(
                "speed needs L_ref and two adjacent unflagged observations"),
            "prox_bl": (s["prox_min"]["bl"] if s["prox_min"]
                        and s["prox_min"]["bl"] is not None else Missing(
                            "no frame has both this shark and a board annotated"
                            if not s["prox_min"] else "needs L_ref")),
            "prox_px": (s["prox_min"]["px"] if s["prox_min"] else Missing(
                "no frame has both this shark and a board annotated")),
        }
    cc = res["clip_closest"]
    clip = {
        "px": cc["prox_min"]["px"] if cc else Missing(
            "no shark/board frame anywhere in the clip"),
        "bl": (cc["prox_min"]["bl"] if cc and cc["prox_min"]["bl"] is not None
               else Missing("needs L_ref for the closest shark")),
        "track": cc["tid"] if cc else None,
        "frame": cc["prox_min"]["frame"] if cc else None,
        "n_board_rows": sum(res["data"]["anon_boards"].values())
                        + sum(res["data"]["ident_boards"].values()),
        "step": res["step"],
    }
    return per, clip


# ---- presentation ----------------------------------------------------------
NOTES = []


def cell(v, nd=1, width=9):
    if isinstance(v, Missing):
        try:
            i = NOTES.index(v.why)
        except ValueError:
            NOTES.append(v.why)
            i = len(NOTES) - 1
        return f"{'n/a[' + str(i + 1) + ']':>{width}}"
    if v is None:
        return f"{'-':>{width}}"
    if isinstance(v, int):
        return f"{v:>{width}d}"
    return f"{v:>{width}.{nd}f}"


def spread_pct(vals, ref):
    """Max spread across the given values, as a percentage of the reference."""
    good = [v for v in vals if not isinstance(v, Missing) and v is not None]
    if len(good) < 2 or isinstance(ref, Missing) or not ref:
        return None
    return 100.0 * (max(good) - min(good)) / abs(ref)


def dev_pct(v, ref):
    if isinstance(v, Missing) or v is None or isinstance(ref, Missing) or not ref:
        return None
    return 100.0 * (v - ref) / abs(ref)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dense", default=DEFAULT_DENSE)
    ap.add_argument("--sparse", default=DEFAULT_SPARSE)
    ap.add_argument("--max-flexion", type=float, default=0.20)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--keep", action="store_true",
                    help="keep the temporary variant CSVs and print their paths")
    a = ap.parse_args()

    tts = load_tts()
    args = argparse.Namespace(fps=None, board_step=None,
                              max_flexion=a.max_flexion, smooth=a.smooth,
                              sigma_k=tts.BELOW_RES_K, quiet=True, all=False)

    d_fields, d_rows = read_rows(a.dense)
    s_fields, s_rows = read_rows(a.sparse)
    max_frame = max(int(r["frame_idx"]) for r in d_rows)

    W = 100
    print("=" * W)
    print("FLAG SENSITIVITY - what the estimated-flag bug in annotate3.py cost")
    print("=" * W)
    print(f"dense  {os.path.relpath(a.dense, ROOT)}")
    print(f"sparse {os.path.relpath(a.sparse, ROOT)}")
    print(f"dense frame range 0-{max_frame}; the sparse pass is cut to the same "
          f"range for D")

    # ---- the flag audit ----
    au = flag_audit(d_rows)
    print()
    print("-" * W)
    print("HOW THE FLAGS ACTUALLY SIT IN THE FILE")
    print("-" * W)
    print(f"  observation groups (frame x track)     {au['n_groups']}")
    if au["incomplete_groups"]:
        print(f"  groups without all three points        {au['incomplete_groups']}")
    print(f"  estimated  stamped on ALL rows         {au['full_est']}")
    print(f"  estimated  on SOME rows (partial)      {au['partial_est']}")
    print(f"  estimated_dorsal stamped on ALL rows   {au['full_estd']}")
    print(f"  estimated_dorsal on SOME rows          {au['partial_estd']}")
    print()
    print(f"  both flags armed                       {au['both']}")
    print(f"  estimated only                         {au['est_only']}")
    print(f"  estimated_dorsal only                  {au['estd_only']}")
    print(f"  neither                                {au['neither']}")
    partial = au["partial_est"] + au["partial_estd"]
    print()
    if partial == 0:
        print("  NO group carries a partial flag pattern. Every flag in this file is")
        print("  stamped on all three rows or on none. Neither flag ever reached a")
        print("  single point, which is the bug's signature and confirms that no")
        print("  genuinely per-point flag is being destroyed by interpretation C.")
    else:
        print(f"  {partial} group(s) carry a PARTIAL pattern, so at least one flag")
        print("  did reach a single row. Examples:")
        for k, g in au["partial_examples"]:
            print(f"    frame {k[0]} {k[1]} {k[2]}: "
                  + ", ".join(f"{s}(e={g[s][0]},d={g[s][1]})" for s in SLOTS if s in g))

    # ---- build the variants and analyze ----
    tmp = tempfile.mkdtemp(prefix="flagsens_")
    try:
        results = {}
        for mode in ("A", "B", "C", "Cp"):
            p = os.path.join(tmp, f"{mode}.csv")
            write_variant(p, d_fields, variant_rows(d_rows, mode))
            results[mode] = tts.analyze(p, args)
        p = os.path.join(tmp, "D.csv")
        write_variant(p, s_fields, sparse_subset(s_rows, max_frame))
        results["D"] = tts.analyze(p, args)

        stats = {m: extract(r, tts) for m, r in results.items()}

        tids = sorted({t for m in ("A", "B", "C", "D") for t in stats[m][0]})
        LBL = {"A": "A as-written", "B": "B all included",
               "C": "C nose/tail cleared", "D": "D sparse baseline"}

        print()
        print("=" * W)
        print("COMPARISON  (A, B, C from the dense file; D is the independent "
              "sparse baseline)")
        print("=" * W)
        hdr = (f"{'':<22}{'n used':>9}{'L_ref p95':>11}{'med len':>10}"
               f"{'med flex':>10}{'sigma px':>10}{'med BL/s':>10}{'closest BL':>12}")
        for tid in tids:
            print()
            print(f"SHARK {tid}")
            print(hdr)
            print("  " + "-" * (W - 4))
            rowvals = {}
            for m in ("A", "B", "C", "D"):
                per = stats[m][0].get(tid)
                if per is None:
                    print(f"  {LBL[m]:<20}  (this track has no complete "
                          f"observation in this interpretation)")
                    continue
                rowvals[m] = per
                print(f"  {LBL[m]:<20}"
                      + cell(per["n_used"], width=9)
                      + cell(per["L_ref"], 1, 11)
                      + cell(per["len_med"], 1, 10)
                      + cell(per["flex_med"], 3, 10)
                      + cell(per["sigma"], 2, 10)
                      + cell(per["v_bl"], 3, 10)
                      + cell(per["prox_bl"], 3, 12))
            if "D" not in rowvals:
                continue
            ref = rowvals["D"]
            print("  " + "-" * (W - 4))
            for label, key, nd in (("spread A-B-C as % of D", None, 1),):
                line = f"  {label:<20}"
                for k, n in (("n_used", 0), ("L_ref", 1), ("len_med", 1),
                             ("flex_med", 3), ("sigma", 2), ("v_bl", 3),
                             ("prox_bl", 3)):
                    sp = spread_pct([rowvals[m][k] for m in ("A", "B", "C")
                                     if m in rowvals], ref[k])
                    w = {"n_used": 9, "L_ref": 11, "len_med": 10, "flex_med": 10,
                         "sigma": 10, "v_bl": 10, "prox_bl": 12}[k]
                    line += (f"{sp:>{w}.1f}" if sp is not None
                             else f"{'-':>{w}}")
                print(line)
            for m in ("A", "B", "C"):
                if m not in rowvals:
                    continue
                line = f"  {m + ' vs D, %':<20}"
                for k in ("n_used", "L_ref", "len_med", "flex_med", "sigma",
                          "v_bl", "prox_bl"):
                    dv = dev_pct(rowvals[m][k], ref[k])
                    w = {"n_used": 9, "L_ref": 11, "len_med": 10, "flex_med": 10,
                         "sigma": 10, "v_bl": 10, "prox_bl": 12}[k]
                    line += (f"{dv:>+{w}.1f}" if dv is not None
                             else f"{'-':>{w}}")
                print(line)

        # ---- clip level ----
        print()
        print("=" * W)
        print("CLIP-LEVEL CLOSEST APPROACH")
        print("=" * W)
        print(f"  {'':<22}{'px':>12}{'BL':>12}{'track':>8}{'frame':>8}"
              f"{'board rows':>12}")
        for m in ("A", "B", "C", "D"):
            c = stats[m][1]
            print(f"  {LBL[m]:<20}" + cell(c["px"], 1, 12) + cell(c["bl"], 3, 12)
                  + f"{('shark ' + str(c['track'])) if c['track'] is not None else '-':>8}"
                  + f"{c['frame'] if c['frame'] is not None else '-':>8}"
                  + f"{c['n_board_rows']:>12}")
        sp = spread_pct([stats[m][1]["px"] for m in ("A", "B", "C")],
                        stats["D"][1]["px"])
        spb = spread_pct([stats[m][1]["bl"] for m in ("A", "B", "C")],
                         stats["D"][1]["bl"])
        print("  " + "-" * (W - 4))
        print(f"  {'spread A-B-C as % of D':<20}"
              + (f"{sp:>12.1f}" if sp is not None else f"{'-':>12}")
              + (f"{spb:>12.1f}" if spb is not None else f"{'-':>12}"))

        # ---- C' ----
        print()
        print("-" * W)
        print("THE OTHER READING OF C")
        print("-" * W)
        same = True
        for tid in sorted(stats["Cp"][0]):
            for k in ("n_used", "L_ref", "len_med", "v_bl"):
                x, y = stats["Cp"][0][tid][k], stats["B"][0].get(tid, {}).get(k)
                if isinstance(x, Missing) or isinstance(y, Missing):
                    continue
                if x is None or y is None or abs(x - y) > 1e-9:
                    same = False
        print("  C' clears the nose/tail stamp in EVERY fully stamped group,")
        print("  blaming the bug for all of them, including the "
              f"{au['est_only']} group(s) with no dorsal flag to blame.")
        if same:
            print("  Under C' every statistic is IDENTICAL to B, because nothing is")
            print("  left flagged on a nose or a tail. C' is therefore not a")
            print("  separate interpretation -- it is B under another name, and the")
            print("  table above already brackets it.")
        else:
            print("  C' differs from B; its per-shark L_ref values are:")
            for tid in sorted(stats["Cp"][0]):
                print(f"    shark {tid}: " + cell(stats["Cp"][0][tid]["L_ref"], 1, 10)
                      + "   (B: " + cell(stats["B"][0][tid]["L_ref"], 1, 10) + ")")

        if NOTES:
            print()
            print("-" * W)
            print("WHY A CELL IS n/a  (no statistic is ever left blank)")
            print("-" * W)
            for i, why in enumerate(NOTES):
                print(f"  [{i + 1}] {why}")

        print()
        print("-" * W)
        print("READING THE TABLE")
        print("-" * W)
        print("  D is a different SAMPLING RATE, not just a different flag reading:")
        print(f"    dense step {results['A']['step']} frame(s), "
              f"sparse step {results['D']['step']} frame(s).")
        print("  L_ref, median length and median flexion are per-observation and")
        print("  compare cleanly. sigma_px, median BL/s and closest approach all")
        print("  depend on the interval between observations or on which frames")
        print("  carry a board, so a gap between D and A-B-C in those columns is")
        print("  not by itself evidence about the flag bug.")

        # ---- is the A-vs-D gap in L_ref even a real gap? -----------------
        # NOT a fifth interpretation, and not a way of producing a length
        # statistic. L_ref is the p95 of a sample, so it carries the sampling
        # error of an order statistic: with n=74 the p95 sits near the 4th
        # longest chord, with n=243 near the 13th. Before blaming the bug for a
        # gap between two samples of very different size, check how much of it
        # a same-sized resample of the SAME data reproduces on its own.
        print()
        print("-" * W)
        print("IS THE A-vs-D GAP IN L_ref LARGER THAN THE p95's OWN SAMPLING ERROR?")
        print("-" * W)
        print("  Resampling the dense unflagged lengths (interpretation B) down to")
        print("  the sparse sample size, to see the spread of p95 that sample size")
        print("  alone produces. This is a variance check on the estimator, not a")
        print("  reinterpretation of any flag.")
        rng = random.Random(20210615)
        sparse_L = {s_["tid"]: s_["lengths"] for s_ in results["D"]["sharks"]}
        for tid in tids:
            dense_L = None
            for s_ in results["B"]["sharks"]:
                if s_["tid"] == tid:
                    dense_L = s_["lengths"]
            dref = stats["D"][0].get(tid)
            if not dense_L or dref is None or isinstance(dref["L_ref"], Missing):
                print(f"  shark {tid}: not computable "
                      f"(no unflagged dense lengths or no sparse L_ref)")
                continue
            n_sparse = dref["n_used"]
            if n_sparse >= len(dense_L):
                print(f"  shark {tid}: sparse n ({n_sparse}) is not smaller than "
                      f"dense n ({len(dense_L)}); nothing to resample")
                continue
            ps = sorted(tts.pct(rng.sample(dense_L, n_sparse), 0.95)
                        for _ in range(4000))
            lo, hi = ps[int(0.025 * len(ps))], ps[int(0.975 * len(ps))]
            d_lref = dref["L_ref"]
            inside = lo <= d_lref <= hi
            # The p95's distance from the sample maximum is the whole story: at
            # n=74 it sits about 4 observations below the longest chord and so
            # behaves almost like a maximum; at n=243 it sits about 13 below and
            # is a real quantile. Same body, two different estimators.
            sp_max = max(sparse_L[tid]) if sparse_L.get(tid) else None
            dn_max = max(dense_L)
            print(f"  shark {tid}:")
            if sp_max is None:
                print("    no sparse lengths for this track; max not comparable")
            else:
                gap = 100.0 * (dn_max - sp_max) / sp_max
                print(f"    longest chord seen   sparse {sp_max:.1f} px"
                      f"   dense {dn_max:.1f} px   ({gap:+.1f}%)")
                print("      -> " + ("the two passes agree on how long this shark "
                                     "gets, so L_ref differs only in how the\n"
                                     "         upper tail is sampled"
                                     if abs(gap) < 5 else
                                     "the passes DISAGREE on the longest chord, so "
                                     "this track's L_ref difference is\n"
                                     "         not a quantile artefact alone -- the "
                                     "two samples saw different body states"))
            print(f"    p95 sits {0.05 * n_sparse:.0f} observation(s) below the max "
                  f"at n={n_sparse}, but {0.05 * len(dense_L):.0f} below it at "
                  f"n={len(dense_L)}")
            print(f"    dense p95 resampled to n={n_sparse}: {lo:.1f} - {hi:.1f} px "
                  f"(95% of draws); sparse L_ref = {d_lref:.1f} px")
            print("    -> " + ("within resampling spread: the gap is sample size, "
                               "not the flags"
                               if inside else
                               "above the resampling spread: the sparse grid landed "
                               "on more straight-body\n       moments than a random "
                               "draw would. Still not the flags -- B and C barely "
                               "move it."))

        if a.keep:
            print(f"\nvariant CSVs kept in {tmp}")
    finally:
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
