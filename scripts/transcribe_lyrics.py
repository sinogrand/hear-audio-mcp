#!/usr/bin/env python3
"""
transcribe_lyrics.py - "Hear" what is actually being sung, and check it
against a reference lyric sheet.

Requires the optional dependency faster-whisper:
    pip install faster-whisper
(Set HF_HOME to control where model weights are cached.)

Usage:
  python transcribe_lyrics.py song.mp3
  python transcribe_lyrics.py song.mp3 --model small --lang zh
  python transcribe_lyrics.py song.mp3 --lyrics lyrics.txt

Outputs (next to the audio, or --out dir):
  <stem>.transcript.json   segments with timestamps
  <stem>.lrc               LRC lyrics from the transcription
  <stem>.alignment.md      diff report vs the reference lyrics (if --lyrics)
"""
import argparse
import difflib
import json
import os
import re
import sys


def fmt_lrc_time(t):
    m = int(t // 60)
    s = t - m * 60
    return "[%02d:%05.2f]" % (m, s)


def _norm_chars(text):
    """Keep only alphanumerics / CJK characters, lowercased."""
    return "".join(ch.lower() for ch in text if ch.isalnum())


def clean_reference(text):
    """Strip [tags], blank lines, parenthetical notes and punctuation."""
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"\[[^\]]*\]", line):
            continue
        line = re.sub(r"[（(].*?[）)]", "", line)  # drop parenthetical notes
        line = line.strip()
        if line:
            lines.append(line)
    ref = _norm_chars("".join(lines))
    return lines, ref


def align_report(ref, hyp, segments):
    """Character-level diff between reference and transcribed lyrics.
    Maps transcript character offsets to approximate timestamps."""
    if not ref:
        return "_Reference lyrics are empty - nothing to compare._"
    # transcript char index -> time (approx, via segment char positions)
    chars = []
    char_times = []
    for seg in segments:
        t = seg["start"]
        for ch in seg["text"]:
            if ch.isalnum():
                chars.append(ch.lower())
                char_times.append(t)
    hyp_ns = "".join(chars)

    sm = difflib.SequenceMatcher(None, ref, hyp_ns, autojunk=False)
    issues = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        ref_part = ref[i1:i2]
        hyp_part = hyp_ns[j1:j2]
        t = char_times[min(j1, len(char_times) - 1)] if char_times else 0.0
        kind = {"replace": "differs", "delete": "missing in vocal",
                "insert": "extra in vocal"}.get(op, op)
        issues.append({
            "time_approx_s": round(float(t), 1),
            "kind": kind,
            "reference": ref_part[:40],
            "heard": hyp_part[:40],
        })
    if not issues:
        return "No mismatches found - the vocal matches the reference lyric sheet."
    out = ["| ~time | kind | reference | heard |", "| --- | --- | --- | --- |"]
    for it in issues[:60]:
        out.append("| %ss | %s | %s | %s |"
                   % (it["time_approx_s"], it["kind"],
                      it["reference"] or "-", it["heard"] or "-"))
    if len(issues) > 60:
        out.append("| ... | | _%d more_ | |" % (len(issues) - 60))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(
        description="Transcribe sung vocals and compare with a lyric sheet.")
    ap.add_argument("audio", help="audio file")
    ap.add_argument("--model", default="base",
                    help="whisper model size: tiny/base/small/medium (default base; "
                         "use small or medium for Chinese)")
    ap.add_argument("--lang", default="auto",
                    help="language code (zh/en/...) or auto")
    ap.add_argument("--lyrics", default=None,
                    help="reference lyrics .txt to compare against")
    ap.add_argument("--out", default=None, help="output directory")
    args = ap.parse_args()

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.stderr.write(
            "[transcribe] faster-whisper is not installed.\n"
            "Install it with:  pip install faster-whisper\n"
            "Tip: set HF_HOME to a writable folder to control the model cache.\n")
        sys.exit(2)

    if not os.path.isfile(args.audio):
        sys.stderr.write("[transcribe] not a file: %s\n" % args.audio)
        sys.exit(2)

    out_dir = args.out or os.path.dirname(os.path.abspath(args.audio))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.audio))[0]

    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    seg_iter, info = model.transcribe(
        args.audio,
        language=None if args.lang == "auto" else args.lang,
        vad_filter=True,
        beam_size=5,
    )
    segments = [{"start": round(float(s.start), 2),
                 "end": round(float(s.end), 2),
                 "text": s.text.strip()} for s in seg_iter]

    out_json = os.path.join(out_dir, stem + ".transcript.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"audio": os.path.abspath(args.audio),
                   "model": args.model,
                   "language": getattr(info, "language", None),
                   "segments": segments}, f, ensure_ascii=False, indent=2)

    out_lrc = os.path.join(out_dir, stem + ".lrc")
    with open(out_lrc, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(fmt_lrc_time(seg["start"]) + seg["text"] + "\n")

    print("[transcribe] OK %s" % args.audio)
    print("             json: %s" % out_json)
    print("             lrc : %s" % out_lrc)
    print("             language: %s | segments: %d"
          % (getattr(info, "language", "?"), len(segments)))

    if args.lyrics:
        with open(args.lyrics, "r", encoding="utf-8") as f:
            ref_lines, ref = clean_reference(f.read())
        hyp = "".join(s["text"] for s in segments)
        report = align_report(ref, hyp, segments)
        out_md = os.path.join(out_dir, stem + ".alignment.md")
        with open(out_md, "w", encoding="utf-8") as f:
            f.write("# Lyric alignment - %s\n\n" % os.path.basename(args.audio))
            f.write(report + "\n")
        print("             alignment: %s" % out_md)


if __name__ == "__main__":
    main()
