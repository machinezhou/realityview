"""Launch the pinned upstream with project-root output, preserving its CLI."""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[2]
upstream = root / 'upstream/open-reality-view'
sys.path.insert(0, str(upstream))
import rv.runtime.run_dir as run_dir
run_dir.REPO = root
runpy.run_path(str(upstream / 'scripts/run_live.py'), run_name='__main__')
