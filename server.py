#!/usr/bin/env python3
"""
hear-audio-mcp - MCP server that gives text-only AI models (ChatGPT, Codex,
any MCP client) access to hear-audio: objective acoustic analysis of audio
files reachable over public URLs.

Tools:
  analyze_audio(url)                 -> full acoustic report (+ plots)
  compare_audio(url_a, url_b)        -> A/B objective comparison
  transcribe_lyrics(url, lyrics?)    -> transcript / alignment (needs faster-whisper)

Transport: Streamable HTTP at /mcp (stateless, JSON responses), designed to
sit behind a Cloudflare named tunnel, e.g. https://audio.sinogrand.net/mcp
"""
import base64
import ipaddress
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import urllib.parse

import requests

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations

ROOT = pathlib.Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
PY = sys.executable

PUBLIC_HOST = os.environ.get("HEAR_PUBLIC_HOST", "audio.sinogrand.net")
PORT = int(os.environ.get("HEAR_PORT", "7860"))
FFMPEG = os.environ.get("FFMPEG_PATH", "")
MAX_BYTES = int(os.environ.get("HEAR_MAX_BYTES", str(80 * 1024 * 1024)))
ALLOW_PRIVATE = os.environ.get("HEAR_ALLOW_PRIVATE", "0") == "1"

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif", ".webm", ".mp4"}
CT_EXT = {"audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/wav": ".wav", "audio/x-wav": ".wav",
          "audio/flac": ".flac", "audio/mp4": ".m4a", "video/mp4": ".m4a", "audio/aac": ".aac",
          "audio/ogg": ".ogg", "audio/opus": ".opus", "audio/aiff": ".aiff", "audio/x-aiff": ".aiff",
          "video/webm": ".webm", "audio/webm": ".webm", "application/octet-stream": ""}

UA = "hear-audio-mcp/1.0 (+https://github.com/sinogrand/hear-audio)"


def _assert_public_host(url: str) -> None:
    if ALLOW_PRIVATE:
        return
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("only http/https URLs are allowed")
    host = p.hostname or ""
    if not host or host.lower() == "localhost":
        raise ValueError("localhost URLs are not allowed")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve host {host}: {e}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise ValueError("URL resolves to a non-public address; refusing to fetch")


def _download(url: str, workdir: pathlib.Path) -> pathlib.Path:
    """Fetch an audio file with SSRF guards, size cap and bounded redirects."""
    cur = url
    for _ in range(6):
        _assert_public_host(cur)
        r = requests.get(cur, stream=True, timeout=(10, 60), allow_redirects=False,
                         headers={"User-Agent": UA, "Accept": "audio/*,*/*;q=0.5"})
        if r.status_code in (301, 302, 303, 307, 308) and "location" in r.headers:
            cur = urllib.parse.urljoin(cur, r.headers["location"])
            r.close()
            continue
        if r.status_code != 200:
            raise ValueError(f"download failed: HTTP {r.status_code} for {cur}")
        length = r.headers.get("Content-Length")
        if length and int(length) > MAX_BYTES:
            raise ValueError(f"file too large ({int(length)} bytes; limit {MAX_BYTES})")
        ct = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        ext = pathlib.Path(urllib.parse.urlparse(cur).path).suffix.lower()
        if ext not in AUDIO_EXTS:
            ext = CT_EXT.get(ct, "")
            if not ext and "octet-stream" not in ct:
                raise ValueError(f"not an audio file (content-type {ct or 'unknown'})")
        if not ext:
            raise ValueError("cannot determine audio format from URL or content-type")
        dest = workdir / ("input" + ext)
        total = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(256 * 1024):
                total += len(chunk)
                if total > MAX_BYTES:
                    raise ValueError(f"file exceeds limit {MAX_BYTES} bytes")
                f.write(chunk)
        r.close()
        if total == 0:
            raise ValueError("downloaded file is empty")
        return dest
    raise ValueError("too many redirects")


def _run(cmd: list[str], timeout: int = 240) -> str:
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    if FFMPEG and not env.get("FFMPEG_PATH"):
        env["FFMPEG_PATH"] = FFMPEG
    p = subprocess.run(cmd, cwd=str(SCRIPTS), capture_output=True, text=True,
                       timeout=timeout, env=env)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout).strip().splitlines()[-8:]
        raise RuntimeError(" ".join(tail)[-900:])
    return p.stdout


def _png_b64(path: pathlib.Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


security = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=["127.0.0.1:*", "localhost:*", PUBLIC_HOST, f"{PUBLIC_HOST}:*"],
    allowed_origins=["http://localhost:*", "http://127.0.0.1:*"],
)

mcp = FastMCP(
    "hear-audio",
    instructions=(
        "hear-audio turns an audio file into an objective acoustic report for text-only models. "
        "Call analyze_audio with a public audio URL to get loudness, true peak, tempo, sections, "
        "spectral balance, clipping and plots. Use compare_audio for A/B decisions between takes. "
        "Reports are objective measurements only; the aesthetic verdict belongs to a human ear."
    ),
    host="127.0.0.1",
    port=PORT,
    stateless_http=True,
    json_response=True,
    transport_security=security,
)


@mcp.tool(
    title="Analyze audio",
    description=(
        "Use this when the user shares a link to a song, take, mix or stem and wants to know how it "
        "actually sounds: loudness (LUFS), true peak, loudness range, tempo, energy sections, "
        "spectral balance, silence and clipping. Returns the full report plus waveform and "
        "spectrogram images. Fetches the audio from a public URL."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True, destructiveHint=False,
                                idempotentHint=True),
)
def analyze_audio(audio_url: str, include_plots: bool = True) -> CallToolResult:
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="hear-mcp-"))
    try:
        audio = _download(audio_url, workdir)
        out = workdir / "report"
        _run([PY, "hear.py", str(audio), "--out", str(out)])
        jsons = sorted(out.glob("*.report.json"))
        mds = sorted(out.glob("*.report.md"))
        if not jsons or not mds:
            raise RuntimeError("hear.py did not produce a report")
        report = json.loads(jsons[0].read_text(encoding="utf-8"))
        content: list = [TextContent(type="text", text=mds[0].read_text(encoding="utf-8"))]
        if include_plots:
            for pat in ("*.waveform.png", "*.spectrogram.png"):
                for img in sorted(out.glob(pat)):
                    content.append(ImageContent(type="image", data=_png_b64(img),
                                                mimeType="image/png"))
        return CallToolResult(content=content, structuredContent=report, isError=False)
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


@mcp.tool(
    title="Compare two takes (A/B)",
    description=(
        "Use this when the user wants to compare two versions (e.g. original vs master) and see "
        "objective differences: loudness delta, true peak, clipping, dynamics, spectral balance. "
        "Fetches both audio files from public URLs."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True, destructiveHint=False,
                                idempotentHint=True),
)
def compare_audio(audio_a_url: str, audio_b_url: str) -> CallToolResult:
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="hear-mcp-"))
    try:
        da = workdir / "a"
        db = workdir / "b"
        da.mkdir()
        db.mkdir()
        a = _download(audio_a_url, da)
        b = _download(audio_b_url, db)
        out = workdir / "cmp"
        out.mkdir()
        _run([PY, "compare.py", str(a), str(b), "--out", str(out)])
        mds = sorted(out.glob("compare.*.md"))
        if not mds:
            raise RuntimeError("compare.py did not produce a report")
        md = mds[0].read_text(encoding="utf-8")
        rows = {}
        for line in md.splitlines():
            m = re.match(r"\| ([^|]+?) \| ([^|]+?) \| ([^|]+?) \|", line)
            if m and m.group(1).strip() not in ("metric", "---"):
                rows[m.group(1).strip()] = {"A": m.group(2).strip(), "B": m.group(3).strip()}
        return CallToolResult(
            content=[TextContent(type="text", text=md)],
            structuredContent={"comparison": rows, "report_md": md},
            isError=False,
        )
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


@mcp.tool(
    title="Transcribe & align lyrics",
    description=(
        "Use this when the user wants to know what is actually being sung and whether it matches "
        "their lyric sheet. Transcribes vocals with faster-whisper, produces timestamps and an LRC, "
        "and diffs against the reference lyrics if provided. Fetches the audio from a public URL."
    ),
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True, destructiveHint=False,
                                idempotentHint=True),
)
def transcribe_lyrics(audio_url: str, lyrics: str | None = None,
                      language: str | None = None, model: str = "small") -> CallToolResult:
    workdir = pathlib.Path(tempfile.mkdtemp(prefix="hear-mcp-"))
    try:
        audio = _download(audio_url, workdir)
        cmd = [PY, "transcribe_lyrics.py", str(audio), "--out", str(workdir / "tr"), "--model", model]
        if language:
            cmd += ["--lang", language]
        if lyrics:
            lyr = workdir / "lyrics.txt"
            lyr.write_text(lyrics, encoding="utf-8")
            cmd += ["--lyrics", str(lyr)]
        _run(cmd, timeout=600)
        tr = workdir / "tr"
        if not tr.exists():
            tr = workdir
        text_parts = []
        for pat in ("*.alignment.md", "*.lrc"):
            for f in sorted(tr.glob(pat)):
                text_parts.append(f"== {f.name} ==\n{f.read_text(encoding='utf-8')}")
        if not text_parts:
            raise RuntimeError("no transcript output produced")
        structured = {}
        for f in sorted(tr.glob("*.transcript.json")):
            structured = json.loads(f.read_text(encoding="utf-8"))
        return CallToolResult(
            content=[TextContent(type="text", text="\n\n".join(text_parts))],
            structuredContent=structured,
            isError=False,
        )
    finally:
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    import datetime
    import faulthandler
    import threading

    _LOGF = open(ROOT / "server.log", "a", encoding="utf-8")

    def _log(msg):
        line = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        print(line, flush=True)
        _LOGF.write(line + "\n")
        _LOGF.flush()

    _log("===== hear-audio-mcp starting (python %s, port %d)" % (sys.version.split()[0], PORT))

    def _watchdog():
        import socket as _s
        import time
        time.sleep(20)
        c = _s.socket()
        c.settimeout(3)
        try:
            c.connect(("127.0.0.1", PORT))
            _log("watchdog: 127.0.0.1:%d is reachable, server healthy" % PORT)
        except Exception as e:
            _log("watchdog: 127.0.0.1:%d NOT reachable (%r); stack dump follows" % (PORT, e))
            faulthandler.dump_traceback(file=_LOGF)
            _LOGF.flush()
        finally:
            c.close()

    threading.Thread(target=_watchdog, daemon=True).start()

    def _loop_probe():
        import asyncio
        try:
            async def _noop():
                return 1
            v = asyncio.run(_noop())
            _log("probe: asyncio.run OK (%r)" % (v,))
        except Exception as e:
            _log("probe: asyncio.run FAILED %r" % (e,))

    threading.Thread(target=_loop_probe, daemon=True).start()

    _log("uvicorn starting: http://127.0.0.1:%d/mcp (public: https://%s/mcp)" % (PORT, PUBLIC_HOST))
    try:
        mcp.run(transport="streamable-http")
    except BaseException as e:
        _log("mcp.run exited with %r" % (e,))
        faulthandler.dump_traceback(file=_LOGF)
        _LOGF.flush()
        raise
