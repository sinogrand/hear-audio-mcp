#!/usr/bin/env python3
"""
hear.py - Give a non-listening AI agent "ears".

Converts an audio file into a structured acoustic report any text-only model
can read: loudness (LUFS / true peak / LRA), BPM estimate, sections and a
dynamics arc, band-energy balance, silence and clipping checks, plus two
images (waveform + spectrogram) for multimodal viewing.

Usage:
  python hear.py song.mp3
  python hear.py song.mp3 --out reports/
  python hear.py take1.mp3 take2.mp3        # batch

Outputs per input file (into --out dir, or a "hear-report" folder next to the audio):
  <stem>.report.json
  <stem>.report.md
  <stem>.waveform.png
  <stem>.spectrogram.png
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

SR = 22050  # analysis sample rate


# ----------------------------------------------------------------------------
# ffmpeg helpers
# ----------------------------------------------------------------------------

def find_ffmpeg():
    env = os.environ.get("FFMPEG_PATH")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg"):
        if os.path.isfile(cand):
            return cand
    return None


def decode_audio(path, ffmpeg):
    cmd = [ffmpeg, "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
           "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "ignore").strip()[:400]
        raise RuntimeError("ffmpeg could not decode %s: %s" % (path, msg))
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    if data.size == 0:
        raise RuntimeError("decoded audio is empty: %s" % path)
    return data


def lufs_analysis(path, ffmpeg):
    """Run ffmpeg loudnorm analysis pass and parse its JSON summary."""
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-i", path,
           "-af", "loudnorm=print_format=json", "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          errors="ignore")
    text = proc.stderr or ""
    idx = text.rfind("{")
    if idx >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[idx:])
            return {
                "lufs_integrated": _safe_float(obj.get("input_i")),
                "true_peak_dbtp": _safe_float(obj.get("input_tp")),
                "lra_lu": _safe_float(obj.get("input_lra")),
                "loudness_thresh_lufs": _safe_float(obj.get("input_thresh")),
            }
        except Exception:
            pass
    return {"lufs_integrated": None, "true_peak_dbtp": None,
            "lra_lu": None, "loudness_thresh_lufs": None}


def _safe_float(v):
    try:
        f = float(v)
        if f != f:  # NaN
            return None
        return f
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------
# analysis blocks
# ----------------------------------------------------------------------------

def basic_stats(x):
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    peak_db = 20 * np.log10(max(peak, 1e-9))
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    rms_db = 20 * np.log10(max(rms, 1e-9))
    crest = peak_db - rms_db if rms_db > -90 else None
    clipped = int(np.sum(np.abs(x) >= 0.9995))
    return {
        "duration_s": round(x.size / SR, 2),
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "crest_factor_db": round(crest, 2) if crest is not None else None,
        "clipped_samples": clipped,
    }


def silence_edges(x, frame=0.05, thresh_db=-50.0):
    n = max(1, int(frame * SR))
    frames = 1 + x.size // n
    pad = frames * n - x.size
    xp = np.pad(x, (0, pad))
    fr = xp.reshape(frames, n)
    rms = np.sqrt(np.mean(np.square(fr), axis=1))
    db = 20 * np.log10(rms + 1e-9)
    nz = np.where(db > thresh_db)[0]
    total = x.size / SR
    if nz.size == 0:
        return {"leading_silence_s": round(total, 2),
                "trailing_silence_s": round(total, 2)}
    lead = nz[0] * n / SR
    trail = max(0.0, total - (nz[-1] + 1) * n / SR)
    return {"leading_silence_s": round(float(min(lead, total)), 2),
            "trailing_silence_s": round(float(trail), 2)}


def estimate_bpm(x):
    hop = 512
    win = 1024
    if x.size < win * 8:
        return {"bpm": None, "confidence": 0.0}
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    env = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    onset = np.maximum(0.0, np.diff(env))
    if onset.size < 16 or np.allclose(onset, onset[0]):
        return {"bpm": None, "confidence": 0.0}
    onset = onset - onset.mean()
    ac = np.correlate(onset, onset, mode="full")[onset.size - 1:]
    fps = SR / hop
    lag_min = int(fps * 60 / 200)  # 200 bpm
    lag_max = int(fps * 60 / 60)   # 60 bpm
    if lag_max >= ac.size or lag_min >= ac.size:
        return {"bpm": None, "confidence": 0.0}
    lags = np.arange(lag_min, lag_max + 1)
    norm = ac[lags] / np.maximum(onset.size - lags, 1)  # unbiased
    if norm.max() <= 0:
        return {"bpm": None, "confidence": 0.0}
    lag_int = int(lags[int(np.argmax(norm))])
    peak = float(norm.max())
    # octave correction: autocorrelation peaks at every multiple of the beat
    # period; if the half-lag (double tempo) is comparably strong, the true
    # tempo is the faster reading.
    half = lag_int // 2
    if half >= lag_min:
        i_half = half - lag_min
        if norm[i_half] > 0.5 * peak:
            lag_int = half
            peak = float(norm[i_half])
    # parabolic interpolation around the peak for sub-lag precision
    i0 = lag_int - lag_min
    lag_f = float(lag_int)
    if 0 < i0 < norm.size - 1:
        y0, y1, y2 = float(norm[i0 - 1]), float(norm[i0]), float(norm[i0 + 1])
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 < delta < 0.5:
                lag_f = lag_int + delta
    bpm = 60.0 * fps / lag_f
    base = ac[0] / max(onset.size, 1)
    conf = float(min(1.0, peak / (base + 1e-9)))
    return {"bpm": round(bpm, 1), "confidence": round(conf, 3)}


def band_energy(x):
    win = 4096
    hop = 2048
    if x.size < win:
        return {"bands": {}, "spectral_centroid_hz": None}
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    window = np.hanning(win).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, 1.0 / SR)
    total = float(spec.sum()) + 1e-12
    defs = [
        ("sub_20_60", 20, 60),
        ("bass_60_250", 60, 250),
        ("lowmid_250_500", 250, 500),
        ("mid_500_2k", 500, 2000),
        ("highmid_2k_6k", 2000, 6000),
        ("high_6k_11k", 6000, 11000),
    ]
    bands = {}
    for name, lo, hi in defs:
        mask = (freqs >= lo) & (freqs < hi)
        bands[name] = round(float(spec[:, mask].sum()) / total, 4)
    centroid = float((spec * freqs).sum() / total)
    return {"bands": bands, "spectral_centroid_hz": round(centroid, 1)}


def rms_curve(x, win_s=1.0, hop_s=1.0):
    win = int(win_s * SR)
    hop = int(hop_s * SR)
    if x.size < win:
        return []
    n = 1 + (x.size - win) // hop
    out = []
    for i in range(n):
        seg = x[i * hop: i * hop + win]
        rms = float(np.sqrt(np.mean(np.square(seg))))
        out.append(round(20 * np.log10(max(rms, 1e-9)), 1))
    return out


def detect_sections(x, win_s=2.0, hop_s=0.5, jump_db=4.0, span_s=8.0):
    """Find energy jumps by comparing each window against the level ~span_s ago
    (a wide baseline catches gradual 2-4s builds that per-step diffs miss)."""
    win = int(win_s * SR)
    hop = int(hop_s * SR)
    if x.size < win * 2:
        return []
    n = 1 + (x.size - win) // hop
    db = np.empty(n)
    for i in range(n):
        seg = x[i * hop: i * hop + win]
        rms = float(np.sqrt(np.mean(np.square(seg))))
        db[i] = 20 * np.log10(max(rms, 1e-9))
    k = max(1, int(3.0 / hop_s))
    pad = k // 2
    db_p = np.pad(db, (pad, pad), mode="edge")
    smooth = np.convolve(db_p, np.ones(k) / k, mode="valid")[:n]
    span = max(1, int(span_s / hop_s))
    bounds = [0]
    for i in range(span, n):
        t = i * hop_s
        if t - bounds[-1] < 8.0:
            continue
        if abs(smooth[i] - smooth[i - span]) > jump_db:
            bounds.append(int(round(t)))
    total_s = x.size / SR
    raw = []
    for k2, start in enumerate(bounds):
        end = bounds[k2 + 1] if k2 + 1 < len(bounds) else total_s
        seg = x[int(start * SR): int(end * SR)]
        if seg.size == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(seg))))
        raw.append({
            "start_s": round(float(start), 1),
            "end_s": round(float(end), 1),
            "mean_rms_dbfs": round(20 * np.log10(max(rms, 1e-9)), 1),
        })
    # merge adjacent segments whose levels are within 2.5 dB
    merged = []
    for s in raw:
        if merged and abs(s["mean_rms_dbfs"] - merged[-1]["mean_rms_dbfs"]) < 2.5:
            merged[-1]["end_s"] = s["end_s"]
            seg = x[int(merged[-1]["start_s"] * SR): int(merged[-1]["end_s"] * SR)]
            rms = float(np.sqrt(np.mean(np.square(seg)))) if seg.size else 1e-9
            merged[-1]["mean_rms_dbfs"] = round(20 * np.log10(max(rms, 1e-9)), 1)
        else:
            merged.append(dict(s))
    sections = []
    for k3, s in enumerate(merged):
        sections.append({
            "index": k3 + 1,
            "start_s": s["start_s"],
            "end_s": s["end_s"],
            "mean_rms_dbfs": s["mean_rms_dbfs"],
        })
    return sections[:16]


# ----------------------------------------------------------------------------
# interpretation hints (rule-based, for a non-listening reader)
# ----------------------------------------------------------------------------

def interpretations(m):
    """Translate metrics into plain-language notes an LLM agent can reason over."""
    out = []
    lufs = m["loudness"].get("lufs_integrated")
    tp = m["loudness"].get("true_peak_dbtp")
    lra = m["loudness"].get("lra_lu")
    crest = m["basic"].get("crest_factor_db")
    if lufs is not None:
        if lufs < -20:
            out.append("Overall level is quiet (%.1f LUFS); typical of a raw take or an unmastered mix." % lufs)
        elif lufs > -8:
            out.append("Overall level is very hot (%.1f LUFS); likely heavily limited - risks listener fatigue and platform loudness pull-down." % lufs)
        else:
            out.append("Integrated loudness %.1f LUFS. Platforms often normalize toward about -14 LUFS, but target loudness is a per-project decision - compare against the target only if one is specified." % lufs)
    if tp is not None and tp > -1.0:
        out.append("True peak %.1f dBTP is above -1.0 dBTP; risk of inter-sample clipping on lossy encoders." % tp)
    if lra is not None:
        if lra < 4:
            out.append("Loudness range is only %.1f LU - the whole track sits at one level; verses/choruses may lack contrast (flat dynamics arc)." % lra)
        elif lra > 15:
            out.append("Loudness range %.1f LU is very wide; check that quiet parts remain audible on phone speakers." % lra)
    if crest is not None and crest < 8:
        out.append("Crest factor %.1f dB is low; the mix is compressed hard - drums and transients may feel squashed." % crest)
    if m["basic"].get("clipped_samples", 0) > 100:
        out.append("Clipped samples detected (%d); likely distortion on peaks." % m["basic"]["clipped_samples"])
    if m["silence"]["leading_silence_s"] > 2.0 or m["silence"]["trailing_silence_s"] > 3.0:
        out.append("Long leading/trailing silence (>2s/3s); trim before release.")
    bpm = m["rhythm"].get("bpm")
    if bpm is None:
        out.append("Tempo could not be estimated reliably; rhythm may be free or very percussion-light.")
    elif m["rhythm"].get("confidence", 0) < 0.15:
        out.append("Tempo estimate %.0f BPM has low confidence; treat as approximate (or a half/double-time reading)." % bpm)
    secs = m["structure"].get("sections", [])
    if len(secs) <= 1:
        out.append("Only one energy section detected - arrangement lacks a clear build/contrast (or the jump threshold missed calm transitions).")
    elif len(secs) >= 3:
        vals = [s["mean_rms_dbfs"] for s in secs]
        if max(vals) - min(vals) >= 6:
            out.append("Clear dynamics arc: loudest section is %.1f dB above the quietest - good verse/chorus contrast." % (max(vals) - min(vals)))
    bands = m["spectrum"].get("bands", {})
    if bands:
        hi = bands.get("high_6k_11k", 0)
        sub = bands.get("sub_20_60", 0)
        if hi < 0.02:
            out.append("Very little energy above 6 kHz (%.1f%%); the mix may sound dull/muffled." % (hi * 100))
        elif hi > 0.25:
            out.append("High band (6-11 kHz) carries %.1f%% of energy; possible harsh sibilance / hiss." % (hi * 100))
        if sub > 0.18:
            out.append("Sub-bass (20-60 Hz) carries %.1f%% of energy; possible muddiness on small speakers." % (sub * 100))
    out.append("Note: these are objective measurements only. Timbral beauty, emotion and vocal naturalness cannot be judged from numbers - a human or audio-capable model must make the final aesthetic call.")
    return out


# ----------------------------------------------------------------------------
# plots
# ----------------------------------------------------------------------------

def make_plots(x, m, out_wave, out_spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # waveform + loudness curve
    t = np.arange(x.size) / SR
    step = max(1, x.size // 4000)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    ax1.plot(t[::step], x[::step], lw=0.4, color="#3b6ea5")
    ax1.set_ylabel("amplitude")
    ax1.set_title("waveform (peak %.1f dBFS, risk-level %.1f LUFS)"
                  % (m["basic"]["peak_dbfs"],
                     m["loudness"]["lufs_integrated"] or 0))
    ax1.grid(alpha=0.25)
    curve = m["loudness_curve"]
    if curve:
        tc = np.arange(len(curve))
        ax2.plot(tc, curve, color="#c96a2b", lw=1.2)
        for s in m["structure"]["sections"][1:]:
            ax2.axvline(s["start_s"], color="#888", ls="--", lw=0.7)
    ax2.set_ylabel("RMS dBFS / 1s window")
    ax2.set_xlabel("seconds")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_wave, dpi=110)
    plt.close(fig)

    # spectrogram
    win = 2048
    hop = 512
    if x.size >= win:
        frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
        window = np.hanning(win).astype(np.float32)
        spec = np.abs(np.fft.rfft(frames * window, axis=1)).T  # [freq, time]
        freqs = np.fft.rfftfreq(win, 1.0 / SR)
        db = 20 * np.log10(spec + 1e-8)
        fig, ax = plt.subplots(figsize=(11, 4.6))
        ax.imshow(db, origin="lower", aspect="auto", cmap="magma",
                  extent=[0, x.size / SR, freqs[0], freqs[-1]],
                  vmin=db.max() - 80, vmax=db.max())
        ax.set_yscale("symlog", linthresh=100)
        ax.set_ylabel("frequency Hz (log)")
        ax.set_xlabel("seconds")
        ax.set_title("spectrogram")
        ax.grid(alpha=0.15)
        fig.tight_layout()
        fig.savefig(out_spec, dpi=110)
        plt.close(fig)
        return True
    return False


# ----------------------------------------------------------------------------
# report writers
# ----------------------------------------------------------------------------

def fmt_row(name, value, unit=""):
    return "| %s | %s%s |" % (name, value, (" " + unit) if unit else "")


def write_markdown(m, audio_path, out_md, has_plots):
    L = []
    L.append("# Listening Report - %s" % os.path.basename(audio_path))
    L.append("")
    L.append("_Generated by hear-audio. Objective measurements for an AI agent that cannot play audio._")
    L.append("")
    L.append("## Overview")
    L.append("")
    L.append("| metric | value |")
    L.append("| --- | --- |")
    L.append(fmt_row("duration", m["basic"]["duration_s"], "s"))
    L.append(fmt_row("integrated loudness", m["loudness"]["lufs_integrated"], "LUFS"))
    L.append(fmt_row("true peak", m["loudness"]["true_peak_dbtp"], "dBTP"))
    L.append(fmt_row("loudness range", m["loudness"]["lra_lu"], "LU"))
    L.append(fmt_row("sample peak", m["basic"]["peak_dbfs"], "dBFS"))
    L.append(fmt_row("RMS", m["basic"]["rms_dbfs"], "dBFS"))
    L.append(fmt_row("crest factor", m["basic"]["crest_factor_db"], "dB"))
    L.append(fmt_row("tempo estimate", m["rhythm"]["bpm"], "BPM (conf %.2f)" % m["rhythm"]["confidence"]))
    L.append(fmt_row("sections detected", len(m["structure"]["sections"])))
    L.append(fmt_row("leading silence", m["silence"]["leading_silence_s"], "s"))
    L.append(fmt_row("trailing silence", m["silence"]["trailing_silence_s"], "s"))
    L.append(fmt_row("clipped samples", m["basic"]["clipped_samples"]))
    L.append("")
    L.append("## Dynamics arc (per-second RMS, dBFS)")
    L.append("")
    L.append("`" + " ".join("%.0f" % v for v in m["loudness_curve"]) + "`")
    L.append("")
    L.append("## Sections (energy segments)")
    L.append("")
    if m["structure"]["sections"]:
        L.append("| # | start | end | mean RMS |")
        L.append("| --- | --- | --- | --- |")
        for s in m["structure"]["sections"]:
            L.append("| %d | %.1fs | %.1fs | %.1f dBFS |"
                     % (s["index"], s["start_s"], s["end_s"], s["mean_rms_dbfs"]))
    else:
        L.append("_No reliable section boundaries detected._")
    L.append("")
    L.append("## Spectral balance")
    L.append("")
    L.append("| band | share of energy |")
    L.append("| --- | --- |")
    labels = {
        "sub_20_60": "sub 20-60 Hz",
        "bass_60_250": "bass 60-250 Hz",
        "lowmid_250_500": "low-mid 250-500 Hz",
        "mid_500_2k": "mid 500-2000 Hz",
        "highmid_2k_6k": "high-mid 2k-6k Hz",
        "high_6k_11k": "high 6-11k Hz",
    }
    for k, v in m["spectrum"]["bands"].items():
        L.append("| %s | %.1f%% |" % (labels.get(k, k), v * 100))
    L.append("")
    L.append("Spectral centroid: %.0f Hz" % m["spectrum"]["spectral_centroid_hz"])
    L.append("")
    L.append("## Automatic notes (rule-based, not aesthetic judgement)")
    L.append("")
    for line in m["notes"]:
        L.append("- " + line)
    if has_plots:
        L.append("")
        L.append("## Images")
        L.append("")
        L.append("- `%s` - waveform with per-second loudness and dashed section boundaries" % os.path.basename(m["_wave_png"]))
        L.append("- `%s` - log-frequency spectrogram" % os.path.basename(m["_spec_png"]))
    L.append("")
    L.append("## Limits")
    L.append("")
    L.append("Numbers cannot judge melody memorability, vocal timbre or emotional impact. "
             "Use `transcribe_lyrics.py` to check what is being sung, and let a human ear make the final call.")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------

def analyze(path, ffmpeg, make_images=False, image_dir=None):
    x = decode_audio(path, ffmpeg)
    m = {
        "file": os.path.abspath(path),
        "basic": basic_stats(x),
        "loudness": lufs_analysis(path, ffmpeg),
        "silence": silence_edges(x),
        "rhythm": estimate_bpm(x),
        "spectrum": band_energy(x),
        "loudness_curve": rms_curve(x),
        "structure": {"sections": detect_sections(x)},
    }
    m["notes"] = interpretations(m)
    if make_images and image_dir:
        stem = os.path.splitext(os.path.basename(path))[0]
        wp = os.path.join(image_dir, stem + ".waveform.png")
        sp = os.path.join(image_dir, stem + ".spectrogram.png")
        m["_wave_png"] = wp
        m["_spec_png"] = sp
        m["_has_plots"] = make_plots(x, m, wp, sp)
    return m


def _public(m):
    return {k: v for k, v in m.items() if not k.startswith("_")}


def process_file(path, ffmpeg, out_dir):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = analyze(path, ffmpeg, make_images=True, image_dir=out_dir)
    has_plots = m.get("_has_plots", False)
    out_json = os.path.join(out_dir, stem + ".report.json")
    out_md = os.path.join(out_dir, stem + ".report.md")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_public(m), f, ensure_ascii=False, indent=2)
    write_markdown(m, path, out_md, has_plots)
    return out_json, out_md, m.get("_wave_png"), m.get("_spec_png")


def main():
    ap = argparse.ArgumentParser(
        description="Turn audio into a structured listening report for AI agents.")
    ap.add_argument("audio", nargs="+", help="audio file(s): mp3/wav/m4a/flac/ogg...")
    ap.add_argument("--out", default=None,
                    help="output directory (default: <audio_dir>/hear-report)")
    args = ap.parse_args()

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        sys.stderr.write(
            "[hear] ffmpeg not found. Install ffmpeg or set FFMPEG_PATH.\n")
        sys.exit(2)

    results = []
    for path in args.audio:
        if not os.path.isfile(path):
            sys.stderr.write("[hear] skip (not a file): %s\n" % path)
            continue
        out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(path)),
                                           "hear-report")
        os.makedirs(out_dir, exist_ok=True)
        try:
            out_json, out_md, wp, sp = process_file(path, ffmpeg, out_dir)
            results.append((path, out_json, out_md, wp, sp))
            print("[hear] OK %s" % path)
            print("       report : %s" % out_md)
            print("       json   : %s" % out_json)
            if wp:
                print("       images : %s | %s" % (wp, sp))
        except Exception as exc:
            sys.stderr.write("[hear] FAILED %s: %s\n" % (path, exc))

    if not results:
        sys.exit(1)


if __name__ == "__main__":
    main()
