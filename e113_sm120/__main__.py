"""CLI entrypoint for `python -m e113_sm120 {info,build,summary}`."""
from __future__ import annotations

import sys

from . import build, device
from .telemetry import print_summary


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python -m e113_sm120 {info|build|summary} [args...]")
        return
    cmd = sys.argv[1]
    rest = sys.argv[2:]
    if cmd == "info":
        device.main()
    elif cmd == "build":
        build.main(rest)
    elif cmd == "summary":
        print_summary()
    else:
        raise SystemExit(f"Unknown command {cmd!r}; expected one of: info, build, summary")


if __name__ == "__main__":
    main()
