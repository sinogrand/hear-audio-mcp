#!/usr/bin/env python3
"""
compare.py - A/B objective comparison of two audio takes, for an AI agent
that cannot listen.

Usage:
  python compare.py takeA.mp3 takeB.mp3
  python compare.py takeA.mp3 takeB.mp3 --out reports/

Output: <out>/compare.<A>_vs_<B>.md
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hear


def main():
    ap = argparse.ArgumentParser(description="A/B compare two audio takes.")
    ap.add_argument("a", help="take A")
    ap.add_argument("b", help="take B")
    ap.add_argument("--out", default=".", help="output directory")
    args = ap.parse_args()

    ffmpeg = hear.find_ffmpeg()
    if not ffmpeg:
        sys.stderr.write("[compare] ffmpeg not found. Install ffmpeg or set FFMPEG_PATH.\n")
        sys.exit(2)

    for p in (args.a, args.b):
        if not os.path.isfile(p):
            sys.stderr.write("[compare] not a file: %s\n" % p)
            sys.exit(2)

    A = hear.analyze(args.a, ffmpeg)
    B = hear.analyze(args.b, ffmpeg)

    rows = [
        ("duration (s)", A["basic"]["duration_s"], B["basic"]["duration_s"]),
        ("integrated loudness (LUFS)", A["loudness"]["lufs_integrated"], B["loudness"]["lufs_integrated"]),
        ("true peak (dBTP)", A["loudness"]["true_peak_dbtp"], B["loudness"]["true_peak_dbtp"]),
        ("loudness range (LU)", A["loudness"]["lra_lu"], B["loudness"]["lra_lu"]),
        ("crest factor (dB)", A["basic"]["crest_factor_db"], B["basic"]["crest_factor_db"]),
        ("tempo est. (BPM)", A["rhythm"]["bpm"], B["rhythm"]["bpm"]),
        ("sections", len(A["structure"]["sections"]), len(B["structure"]["sections"])),
        ("spectral centroid (Hz)", A["spectrum"]["spectral_centroid_hz"], B["spectrum"]["spectral_centroid_hz"]),
        ("high 6-11k share", _pct(A["spectrum"]["bands"].get("high_6k_11k")),
         _pct(B["spectrum"]["bands"].get("high_6k_11k"))),
        ("sub 20-60 share", _pct(A["spectrum"]["bands"].get("sub_20_60")),
         _pct(B["spectrum"]["bands"].get("sub_20_60"))),
        ("clipped samples", A["basic"]["clipped_samples"], B["basic"]["clipped_samples"]),
    ]

    nameA = os.path.basename(args.a)
    nameB = os.path.basename(args.b)
    lines = ["# A/B Comparison", "",
             "- A: %s" % nameA, "- B: %s" % nameB, "",
             "| metric | A | B |", "| --- | --- | --- |"]
    for name, va, vb in rows:
        lines.append("| %s | %s | %s |" % (name, va, vb))
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("### A")
    for n in A["notes"]:
        lines.append("- " + n)
    lines.append("")
    lines.append("### B")
    for n in B["notes"]:
        lines.append("- " + n)
    lines.append("")
    lines.append("_Objective data only - the final aesthetic choice needs a human ear._")

    os.makedirs(args.out, exist_ok=True)
    stem = "%s_vs_%s" % (os.path.splitext(nameA)[0], os.path.splitext(nameB)[0])
    out_md = os.path.join(args.out, "compare.%s.md" % stem)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[compare] OK")
    print("          report: %s" % out_md)


def _pct(v):
    return "%.1f%%" % (v * 100) if isinstance(v, float) else "-"


if __name__ == "__main__":
    main()
