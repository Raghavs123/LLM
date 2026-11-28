"""Run two real `llmrouter ask` commands and save what the terminal showed.

    python scripts/record_demo.py            -> reports/demo_output.txt
    python scripts/make_demo_gif.py          -> docs/demo.gif (animation of that text)

The GIF is drawn from this real output; it is not a screen capture.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = [
    "What is the capital of Japan?",
    "A box holds 12 eggs. How many boxes do 150 eggs need?",
]


def main() -> int:
    lines = []
    for q in QUESTIONS:
        cmd = [sys.executable, "-m", "llmrouter", "ask", q]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
        lines += [f'$ llmrouter ask "{q}"', *out.splitlines(), ""]
    path = ROOT / "reports" / "demo_output.txt"
    path.write_bytes(("\n".join(lines)).encode("utf-8"))
    print(path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
