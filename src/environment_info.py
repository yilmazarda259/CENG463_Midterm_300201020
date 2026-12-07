"""Writes a compact hardware/software summary to results/environment.txt."""
import os
import platform
import subprocess
import sys

import matplotlib
import numpy
import pandas
import scipy
import sklearn

from common import ROOT

try:
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                         text=True).stdout.strip() or platform.processor()
    mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                             text=True).stdout.strip()) / 2**30
except Exception:  # non-macOS
    cpu, mem = platform.processor(), float("nan")
lines = [
    f"OS: {platform.platform()}",
    f"CPU: {cpu} ({os.cpu_count()} logical cores), RAM: {mem:.0f} GB, GPU: not used",
    f"Python: {sys.version.split()[0]}",
    f"numpy {numpy.__version__}, pandas {pandas.__version__}, scipy {scipy.__version__}, "
    f"scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}",
    "Global random seed: 42 (splits, models, bootstrap, noise draws)",
]
(ROOT / "results" / "environment.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
