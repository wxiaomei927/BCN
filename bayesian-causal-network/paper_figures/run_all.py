"""Render all available Chapter 5 paper figures matching 图.docx & reference scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "plot_fig2_ablation.py",
    "plot_fig3_sensitivity.py",
    "plot_fig4_methods_time.py",
    "plot_fig5_modules_time.py",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"\n=== Running {script} ===", flush=True)
        proc = subprocess.run([sys.executable, str(HERE / script)], check=True)
        assert proc.returncode == 0
    print("\nAll available paper figures rendered cleanly.", flush=True)


if __name__ == "__main__":
    main()
