"""Capture same-input fill/blend pairs; bypass only ground_fill's output."""
import argparse
import atexit
import json
from pathlib import Path
import runpy
import sys

p = argparse.ArgumentParser(add_help=False)
p.add_argument('--diagnostic-dir', required=True)
a, rest = p.parse_known_args()
root = Path(__file__).resolve().parents[2]
dest = Path(a.diagnostic_dir).resolve()
if not dest.is_relative_to(root / 'runs'):
    p.error('diagnostic directory must be under project runs')
dest.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(root / 'upstream/open-reality-view'))
import numpy as np
from PIL import Image, ImageDraw
import rv.compose.fill as fill

original = fill.ground_fill
rows = []

def diagnose(rgb, alpha, depth, K, T_wc, ground_z, fallback, **kwargs):
    filled = original(rgb, alpha, depth, K, T_wc, ground_z, fallback, **kwargs)
    plain = rgb * alpha[..., None] + fallback * (1 - alpha[..., None])
    index = len(rows)
    delta = (filled - plain).abs().mean(-1) * 255
    rows.append({'call': index, 'alpha_lt_05_fraction': float((alpha < .5).float().mean()),
                 'changed_gt10_fraction': float((delta > 10).float().mean()),
                 'mean_abs_rgb_difference_255': float(delta.mean())})
    if index in (20, 60, 100, 140, 180):
        panels = []
        for tensor, label in ((filled, 'Original interpolation'), (plain, 'Bypass: photo geometry + background'),
                              ((1-alpha)[..., None].expand_as(rgb), 'Transparency (white = no coverage)')):
            arr = (tensor.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            panel = Image.fromarray(arr)
            ImageDraw.Draw(panel).text((12, 12), f'call {index}: {label}', fill='red', stroke_width=1, stroke_fill='white')
            panels.append(panel)
        sheet = Image.new('RGB', (panels[0].width, panels[0].height * 3))
        for j, panel in enumerate(panels):
            sheet.paste(panel, (0, panel.height * j))
        sheet.save(dest / f'pair_{index:03d}.jpg', quality=92)
    return plain

fill.ground_fill = diagnose
atexit.register(lambda: (dest / 'pairs.json').write_text(json.dumps(rows, indent=2) + '\n'))
sys.argv = [str(root / 'work/scripts/run_p0.py'), *rest]
runpy.run_path(sys.argv[0], run_name='__main__')
