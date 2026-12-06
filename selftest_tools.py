"""Direct-call self test for the MCP tool functions (no HTTP transport)."""
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server

URL_A = "https://upload.wikimedia.org/wikipedia/commons/c/c8/Example.ogg"
URL_B = "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3"


def unwrap(fn):
    return getattr(fn, "fn", fn)


def main():
    ok = 0
    try:
        r = unwrap(server.analyze_audio)(URL_A, include_plots=True)
        kinds = [type(c).__name__ for c in r.content]
        print("analyze_audio OK; content:", kinds)
        print("  structured keys:", list((r.structuredContent or {}).keys()))
        ok += 1
    except Exception:
        print("analyze_audio FAIL")
        traceback.print_exc()

    try:
        r = unwrap(server.compare_audio)(URL_A, URL_B)
        rows = (r.structuredContent or {}).get("comparison", {})
        print("compare_audio OK; rows:", len(rows), "| first:", next(iter(rows.items()), None))
        ok += 1
    except Exception:
        print("compare_audio FAIL")
        traceback.print_exc()

    print("SELFTEST %d/2 passed" % ok)
    return 0 if ok == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
