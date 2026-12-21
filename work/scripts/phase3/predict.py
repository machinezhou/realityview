"""Run only the existing model on the new tangent bank inside the isolated mount."""
from pathlib import Path
import sys

import motion_gmos

if __name__ == '__main__':
    motion_gmos.BASE = Path(sys.argv[1])
    motion_gmos.ROOT = motion_gmos.BASE.parent/'segmentation'
    (motion_gmos.ROOT/'runs').mkdir()
    motion_gmos.run(motion_gmos.ROOT/'runs/masks', 2)
