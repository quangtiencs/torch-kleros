"""Run the measurements of draft design 0026 for both heads of this folder.

Run: .venv/bin/python proto.py [rows]   (rows per regime; default 400 and 2000)
"""

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent

if __name__ == "__main__":
    rows = sys.argv[1:2]
    for script, default in (("measure_tn.py", "400"), ("measure_skt.py", "2000")):
        print(f"== {script}", flush=True)
        sys.argv = [script, rows[0] if rows else default]
        runpy.run_path(str(HERE / script), run_name="__main__")
