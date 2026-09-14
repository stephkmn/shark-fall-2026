#!/usr/bin/env python3
"""
consolidate.py -- extract the split Google Drive zips and merge them back into
one directory tree.

Google Drive splits a folder download over 2GB into several zips, each holding a
PARTIAL slice of the SAME tree. This walks every archive, merges the slices, and
routes each video to data/originals/ or data/derived/ based on the manifest at
audit/derived_videos.txt.

Nothing here modifies or deletes the source .zip files -- they are only ever
opened read-only.

    python3 tools/consolidate.py --dry-run     # print the plan, touch nothing
    python3 tools/consolidate.py               # do it
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv", ".mts", ".m2ts"}
SIDECAR_EXTS = {".srt", ".lrf", ".csv", ".json", ".txt", ".xml"}

# Basenames that get routed to data/derived/. The file is the source of truth;
# it is created (seeded with this list) if it does not exist.
DEFAULT_MANIFEST = """# Videos that are DERIVED, not raw footage.
# One basename per line. Case-insensitive. "#" starts a comment.
# Anything listed here is routed to data/derived/ instead of data/originals/.
# This file is the source of truth -- nothing is excluded by filename pattern.

example_vid_1_trimmed_tracking.mp4
example_vid_2_tracking.mp4
example_vid_3_tracking.mp4
example_vid_5_tracking.mp4
multi_shark.mp4
single_shark.mp4
test_new_1.mp4
test_new_1_trimmed.mp4
test_new_2.mp4
test_new_3.mp4
test_new_4.mp4
test_new_6.mp4
test_new_8.mp4
test_new_8_trimmed.mp4
Tracking_example_1.mp4
Tracking_example_2_before_enhancement.mp4
Tracking_example_2_enhanced.mp4
Tracking_example_3.mp4
"""

# Substrings that make a NOT-in-manifest video worth a human look. These only
# ever produce a warning in the report -- they never move or exclude a file.
SUSPICIOUS_TOKENS = (
    "tracking", "trimmed", "enhanced", "annotated", "output", "result", "copy",
)

MARKER = ".extract_complete"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def human(n: int) -> str:
    f = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if f < 1024 or unit == "TB":
            return f"{f:.0f} {unit}" if unit == "B" else f"{f:.1f} {unit}"
        f /= 1024
    return f"{f:.1f} TB"


def is_junk(name: str) -> bool:
    """macOS / Drive cruft we never want in the merged tree."""
    base = os.path.basename(name)
    return (
        "__MACOSX" in name.split("/")
        or base == ".DS_Store"
        or base.startswith("._")
        or base == MARKER
    )


def sha256(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def same_file(a: Path, b: Path, verify_hash: bool) -> bool:
    """Cheap identity check. Sizes must match; mtime match is accepted as
    identical unless --verify-hash forces a full SHA-256 of both sides."""
    sa, sb = a.stat(), b.stat()
    if sa.st_size != sb.st_size:
        return False
    if not verify_hash and int(sa.st_mtime) == int(sb.st_mtime):
        return True
    return sha256(a) == sha256(b)


def load_manifest(path: Path) -> set[str]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_MANIFEST)
        print(f"  created manifest {path} (seeded with {DEFAULT_MANIFEST.count('.mp4')} entries)")
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(line.lower())
    return names


# --------------------------------------------------------------------------
# step 1 -- extraction (idempotent, read-only on the zips)
# --------------------------------------------------------------------------

def extract_all(zips: list[Path], extract_root: Path, dry_run: bool) -> None:
    print("\n=== ARCHIVES ===")
    for z in zips:
        dest = extract_root / z.stem
        with zipfile.ZipFile(z) as zf:  # read-only; the zip is never written
            members = [m for m in zf.infolist() if not m.is_dir() and not is_junk(m.filename)]
            total = sum(m.file_size for m in members)
            done = (dest / MARKER).exists()
            state = "already extracted" if done else "NEEDS EXTRACTION"
            print(f"  {z.name}")
            print(f"      zip {human(z.stat().st_size):>10}  "
                  f"{len(members):>3} files  {human(total):>9} unpacked  [{state}]")
            if done or dry_run:
                continue
            dest.mkdir(parents=True, exist_ok=True)
            for i, m in enumerate(members, 1):
                zf.extract(m, dest)
                print(f"      [{i}/{len(members)}] {m.filename}", flush=True)
            (dest / MARKER).write_text(datetime.now(timezone.utc).isoformat())


# --------------------------------------------------------------------------
# step 2 -- scan the extracted slices and build the merged plan
# --------------------------------------------------------------------------

def scan(extract_root: Path) -> dict[str, list[dict]]:
    """relative path inside the archive -> [ {archive, src, size}, ... ]"""
    by_rel: dict[str, list[dict]] = defaultdict(list)
    for archive_dir in sorted(p for p in extract_root.iterdir() if p.is_dir()):
        for root, dirs, files in os.walk(archive_dir):
            dirs[:] = [d for d in dirs if d != "__MACOSX"]
            for fn in sorted(files):
                full = Path(root) / fn
                rel = full.relative_to(archive_dir).as_posix()
                if is_junk(rel):
                    continue
                by_rel[rel].append(
                    {"archive": archive_dir.name, "src": full, "size": full.stat().st_size}
                )
    return by_rel


def route(by_rel: dict[str, list[dict]], manifest: set[str]) -> dict[str, str]:
    """Decide originals/ vs derived/ for every relative path.

    Videos: manifest membership, nothing else.
    Sidecars (.json/.srt/...): follow the video of the same stem if there is one,
    otherwise follow whatever the videos in that same folder did. A sidecar
    belongs next to the footage it describes.
    """
    dest_of: dict[str, str] = {}
    video_bucket: dict[str, str] = {}   # rel -> bucket, videos only
    for rel in by_rel:
        ext = Path(rel).suffix.lower()
        if ext in VIDEO_EXTS:
            bucket = "derived" if Path(rel).name.lower() in manifest else "originals"
            dest_of[rel] = bucket
            video_bucket[rel] = bucket

    # index videos by folder and by stem so sidecars can follow them
    by_folder: dict[str, list[str]] = defaultdict(list)
    for rel, bucket in video_bucket.items():
        by_folder[os.path.dirname(rel)].append(bucket)
    stem_bucket = {
        (os.path.dirname(r), Path(r).stem.lower()): b for r, b in video_bucket.items()
    }

    for rel in by_rel:
        if rel in dest_of:
            continue
        folder, stem = os.path.dirname(rel), Path(rel).stem.lower()
        if (folder, stem) in stem_bucket:                      # exact sidecar
            dest_of[rel] = stem_bucket[(folder, stem)]
        elif by_folder.get(folder):                            # folder majority
            buckets = by_folder[folder]
            dest_of[rel] = "derived" if buckets.count("derived") >= buckets.count("originals") else "originals"
        else:
            dest_of[rel] = "originals"
    return dest_of


def review_list(by_rel: dict[str, list[dict]], manifest: set[str]) -> list[tuple[str, list[str]]]:
    """Videos NOT in the manifest that still look derived. Warning only."""
    videos = [r for r in by_rel if Path(r).suffix.lower() in VIDEO_EXTS]
    stems = {r: Path(r).stem.lower() for r in videos}
    flagged = []
    for rel in sorted(videos):
        if Path(rel).name.lower() in manifest:
            continue
        reasons = []
        low = Path(rel).name.lower()
        for tok in SUSPICIOUS_TOKENS:
            if tok in low:
                reasons.append(f"contains '{tok}'")
        me = stems[rel]
        longer = sorted(
            Path(o).name for o in videos
            if o != rel and stems[o] != me and stems[o].startswith(me)
        )
        if longer:
            reasons.append("stem is a prefix of: " + ", ".join(longer[:3])
                           + (f" (+{len(longer)-3} more)" if len(longer) > 3 else ""))
        if reasons:
            flagged.append((rel, reasons))
    return flagged


# --------------------------------------------------------------------------
# step 3 -- place files, resolving collisions
# --------------------------------------------------------------------------

def consolidate(by_rel, dest_of, data_root, dry_run, move, verify_hash):
    """Returns (placed, duplicates, collisions, skipped_existing)."""
    placed, duplicates, collisions, skipped = [], [], [], []
    total_bytes = sum(e["size"] for entries in by_rel.values() for e in entries)
    moved_bytes = 0
    verb = "move" if move else "copy"

    print(f"\n=== {'PLAN' if dry_run else 'CONSOLIDATING'} ===")
    for rel in sorted(by_rel):
        bucket = dest_of[rel]
        dest = data_root / bucket / rel
        entries = by_rel[rel]
        winner: Path | None = None   # what now lives at `dest`

        for entry in entries:
            src, archive = entry["src"], entry["archive"]
            moved_bytes += entry["size"]
            pct = 100 * moved_bytes / total_bytes if total_bytes else 100

            target = dest
            if winner is None and dest.exists():
                # a previous run already put something here
                if same_file(src, dest, verify_hash):
                    skipped.append(rel)
                    winner = dest
                    print(f"  [{pct:5.1f}%] skip (already present) {bucket}/{rel}")
                    continue
                winner = dest   # differs -> fall through to collision handling

            if winner is not None:
                # second (or later) copy of this same relative path
                if not dry_run and winner.exists() and same_file(src, winner, verify_hash):
                    duplicates.append((rel, archive))
                    print(f"  [{pct:5.1f}%] duplicate, skipped  {bucket}/{rel}  <- {archive}")
                    continue
                if dry_run and same_file(src, entries[0]["src"], verify_hash):
                    duplicates.append((rel, archive))
                    print(f"  [{pct:5.1f}%] duplicate, skipped  {bucket}/{rel}  <- {archive}")
                    continue
                # genuinely different content under the same path -- keep both
                stem, ext = Path(rel).stem, Path(rel).suffix
                target = dest.with_name(f"{stem}__from_{archive}{ext}")
                other = entries[0]
                collisions.append({
                    "relative_path": rel,
                    "archive_a": other["archive"],
                    "archive_b": archive,
                    "size_a": other["size"],
                    "size_b": entry["size"],
                    "sha256_a": sha256(other["src"]),
                    "sha256_b": sha256(src),
                    "resolved_a": f"{bucket}/{rel}",
                    "resolved_b": f"{bucket}/{target.relative_to(data_root / bucket).as_posix()}",
                })
                print(f"  [{pct:5.1f}%] COLLISION, kept both  {bucket}/{rel}  <- {archive}")

            print(f"  [{pct:5.1f}%] {verb} {human(entry['size']):>9}  "
                  f"{bucket}/{target.relative_to(data_root / bucket).as_posix()}", flush=True)
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                if move:
                    shutil.move(str(src), str(target))
                else:
                    shutil.copy2(src, target)
            placed.append({"rel": rel, "bucket": bucket, "size": entry["size"],
                           "archive": archive, "dest": target})
            if winner is None:
                winner = target
    return placed, duplicates, collisions, skipped


# --------------------------------------------------------------------------
# step 4 -- report
# --------------------------------------------------------------------------

def srt_preview(by_rel, extract_root, data_root) -> list[str]:
    """First 20 lines of an .srt if we have one, plus a muxed-subtitle check.

    DJI writes per-frame GPS/altitude to .SRT sidecars, but some workflows
    (e.g. re-encoding through VLC) mux them into the MP4 as a subtitle track
    instead, in which case no loose .srt survives the download.
    """
    out = []
    srts = [r for r in by_rel if r.lower().endswith(".srt")]
    if srts:
        sample = by_rel[srts[0]][0]["src"]
        out.append(f"Found {len(srts)} loose .srt sidecar(s). First 20 lines of `{srts[0]}`:\n")
        out.append("```")
        with open(sample, "r", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= 20:
                    break
                out.append(line.rstrip("\n"))
        out.append("```")
        return out

    out.append("**No loose `.srt` sidecars in any archive.**\n")
    # Are they muxed into the videos instead?
    if shutil.which("ffprobe"):
        vids = [r for r in by_rel if Path(r).suffix.lower() in VIDEO_EXTS]
        if vids:
            probe = by_rel[sorted(vids)[0]][0]["src"]
            try:
                res = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "s",
                     "-show_entries", "stream=index,codec_name", "-of", "csv=p=0", str(probe)],
                    capture_output=True, text=True, timeout=60,
                )
                if res.stdout.strip():
                    out.append(
                        f"However, `{sorted(vids)[0]}` carries an embedded subtitle stream "
                        f"(`{res.stdout.strip()}`) -- the telemetry is muxed **inside** the MP4, "
                        "not stored alongside it. It can be demuxed with ffmpeg.\n")
                else:
                    out.append(f"`ffprobe` found no subtitle stream in `{sorted(vids)[0]}` either.\n")
            except Exception as exc:
                out.append(f"(ffprobe check failed: {exc})\n")
    else:
        out.append("(install ffmpeg to check whether telemetry is muxed inside the MP4s)\n")

    existing = data_root.parent / "audit" / "srt"
    if existing.is_dir():
        found = sorted(existing.glob("*.srt"))
        if found:
            out.append(f"`audit/srt/` already holds **{len(found)}** demuxed .srt files "
                       "from an earlier pass. First 20 lines of "
                       f"`audit/srt/{found[0].name}`:\n")
            out.append("```")
            with open(found[0], "r", errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i >= 20:
                        break
                    out.append(line.rstrip("\n"))
            out.append("```")
    return out


def write_report(path, zips, by_rel, dest_of, placed, duplicates, collisions,
                 skipped, flagged, extract_root, data_root, dry_run):
    L = []
    A = L.append
    A("# Consolidation report")
    A("")
    A(f"Generated {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}"
      + ("  \n**DRY RUN -- nothing was moved.**" if dry_run else ""))
    A("")
    A("Source archives are opened read-only and are never modified or deleted.")
    A("")

    A("## Archives")
    A("")
    A("| archive | zip size | files | unpacked |")
    A("|---|---:|---:|---:|")
    per_archive = defaultdict(lambda: [0, 0])
    for entries in by_rel.values():
        for e in entries:
            per_archive[e["archive"]][0] += 1
            per_archive[e["archive"]][1] += e["size"]
    for z in zips:
        n, b = per_archive.get(z.stem, [0, 0])
        A(f"| {z.name} | {human(z.stat().st_size)} | {n} | {human(b)} |")
    tz = sum(z.stat().st_size for z in zips)
    tn = sum(v[0] for v in per_archive.values())
    tb = sum(v[1] for v in per_archive.values())
    A(f"| **total** | **{human(tz)}** | **{tn}** | **{human(tb)}** |")
    A("")

    A("## Merged tree")
    A("")
    for bucket in ("originals", "derived"):
        rels = [r for r in by_rel if dest_of[r] == bucket]
        folders = defaultdict(lambda: [0, 0])
        for r in rels:
            folders[os.path.dirname(r) or "."][0] += 1
            folders[os.path.dirname(r) or "."][1] += by_rel[r][0]["size"]
        bn = sum(v[0] for v in folders.values())
        bb = sum(v[1] for v in folders.values())
        A(f"### `data/{bucket}/` -- {bn} files, {human(bb)}")
        A("")
        if not folders:
            A("_(empty)_")
            A("")
            continue
        A("| folder | files | size |")
        A("|---|---:|---:|")
        for folder in sorted(folders):
            n, b = folders[folder]
            A(f"| `{folder}/` | {n} | {human(b)} |")
        A("")

    A("## Subfolder names found")
    A("")
    A("Listed verbatim, exactly as they appear inside the archives. No renaming "
      "or interpretation has been applied.")
    A("")
    names = set()
    for r in by_rel:
        parts = os.path.dirname(r).split("/")
        for p in parts:
            if p:
                names.add(p)
    for n in sorted(names, key=str.lower):
        A(f"- `{n}`")
    A("")

    A("## Duplicates and collisions")
    A("")
    A(f"- Exact duplicates skipped (same path, identical bytes): **{len(duplicates)}**")
    A(f"- True collisions kept (same path, different bytes): **{len(collisions)}**")
    A(f"- Already present from an earlier run, left alone: **{len(skipped)}**")
    if collisions:
        A("")
        A("Both sides of every collision were kept; see `audit/collisions.csv`.")
        A("")
        A("| path | archive A | archive B | resolved as |")
        A("|---|---|---|---|")
        for c in collisions:
            A(f"| `{c['relative_path']}` | {c['archive_a']} | {c['archive_b']} | `{c['resolved_b']}` |")
    A("")

    A("## REVIEW -- possible derived files not in the manifest")
    A("")
    A("These were **not** moved to `data/derived/`. They are not in "
      "`audit/derived_videos.txt`, so they were treated as originals. Listed here "
      "only so you can decide. To reclassify one, add its basename to the manifest "
      "and re-run.")
    A("")
    if not flagged:
        A("_Nothing flagged._")
    else:
        # A leading "Copy of " is a Google Drive download artifact, not a sign
        # the file is derived -- split those out so the list stays readable.
        drive_only, real = [], []
        for rel, reasons in flagged:
            if reasons == ["contains 'copy'"] and Path(rel).name.startswith("Copy of "):
                drive_only.append(rel)
            else:
                real.append((rel, reasons))
        if real:
            A("**Worth a look:**")
            A("")
            for rel, reasons in real:
                A(f"- `{rel}`")
                for r in reasons:
                    A(f"    - {r}")
            A("")
        if drive_only:
            A(f"**Low signal -- {len(drive_only)} file(s) matched only on `copy`, "
              "because every raw clip carries Google Drive's `Copy of ` prefix. "
              "This is a download artifact, not evidence the file is derived:**")
            A("")
            A("<details><summary>show all</summary>")
            A("")
            for rel in drive_only:
                A(f"- `{rel}`")
            A("")
            A("</details>")
    A("")

    A("## Non-video files")
    A("")
    side = sorted(r for r in by_rel if Path(r).suffix.lower() in SIDECAR_EXTS)
    if not side:
        A("_None found._")
    else:
        A("| path | size | routed to |")
        A("|---|---:|---|")
        for r in side:
            A(f"| `{r}` | {human(by_rel[r][0]['size'])} | `data/{dest_of[r]}/` |")
    A("")

    A("### DJI telemetry (.srt)")
    A("")
    L.extend(srt_preview(by_rel, extract_root, data_root))
    A("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd(), help="project root (default: cwd)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, change nothing")
    ap.add_argument("--move", action="store_true",
                    help="move instead of copy out of extracted/ (saves disk, destroys the staging copy)")
    ap.add_argument("--verify-hash", action="store_true",
                    help="SHA-256 every file even when size+mtime already match")
    args = ap.parse_args()

    root = args.root.resolve()
    extract_root = root / "extracted"
    data_root = root / "data"
    audit_root = root / "audit"

    zips = sorted(root.glob("*.zip"))
    if not zips:
        print(f"No .zip archives in {root}", file=sys.stderr)
        return 1

    print(f"root: {root}")
    print(f"mode: {'DRY RUN (nothing will be written)' if args.dry_run else ('MOVE' if args.move else 'COPY')}")

    manifest = load_manifest(audit_root / "derived_videos.txt")
    print(f"manifest: {len(manifest)} derived basenames")

    extract_all(zips, extract_root, args.dry_run)

    if not extract_root.exists():
        print("\nNothing extracted yet -- re-run without --dry-run to extract.")
        return 0

    by_rel = scan(extract_root)
    dest_of = route(by_rel, manifest)
    flagged = review_list(by_rel, manifest)

    n_files = sum(len(v) for v in by_rel.values())
    unique_bytes = sum(v[0]["size"] for v in by_rel.values())
    all_bytes = sum(e["size"] for v in by_rel.values() for e in v)

    print("\n=== SPACE ===")
    print(f"  unique relative paths : {len(by_rel)}")
    print(f"  file instances        : {n_files}")
    print(f"  bytes in extracted/   : {human(all_bytes)}")
    if args.move:
        print(f"  additional space req. : ~0 (moving, not copying)")
    else:
        print(f"  additional space req. : {human(unique_bytes)}  (extracted/ is kept)")
        print(f"  peak on-disk total    : {human(all_bytes + unique_bytes)} "
              f"+ {human(sum(z.stat().st_size for z in zips))} of zips")
    usage = shutil.disk_usage(root)
    print(f"  free on this volume   : {human(usage.free)}")
    if not args.move and unique_bytes > usage.free:
        print("  *** NOT ENOUGH FREE SPACE -- use --move ***")
        return 1

    placed, duplicates, collisions, skipped = consolidate(
        by_rel, dest_of, data_root, args.dry_run, args.move, args.verify_hash)

    # collisions.csv
    cols = ["relative_path", "archive_a", "archive_b", "size_a", "size_b",
            "sha256_a", "sha256_b", "resolved_a", "resolved_b"]
    if not args.dry_run:
        audit_root.mkdir(parents=True, exist_ok=True)
        with open(audit_root / "collisions.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(collisions)

    report = audit_root / "consolidate_report.md"
    if args.dry_run:
        report = audit_root / "consolidate_report.DRYRUN.md"
    write_report(report, zips, by_rel, dest_of, placed, duplicates, collisions,
                 skipped, flagged, extract_root, data_root, args.dry_run)

    print("\n=== SUMMARY ===")
    print(f"  placed              : {len(placed)}")
    print(f"  exact duplicates    : {len(duplicates)}")
    print(f"  true collisions     : {len(collisions)}")
    print(f"  already present     : {len(skipped)}")
    print(f"  flagged for REVIEW  : {len(flagged)}")
    print(f"  report              : {report.relative_to(root)}")
    if not args.dry_run:
        print(f"  collisions.csv      : audit/collisions.csv")
    print("\nSource .zip archives untouched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
