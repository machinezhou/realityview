"""Run the pinned baseline with one explicit virtual camera height override."""
import argparse
from pathlib import Path
import runpy
import sys
p=argparse.ArgumentParser(add_help=False)
p.add_argument('--camera-height',type=float,required=True)
a,rest=p.parse_known_args()
if not 0.5<=a.camera_height<=40:p.error('camera height must be between 0.5 and 40 metres')
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'upstream/open-reality-view'))
import rv.geometry.camera as camera
OriginalCamera=camera.OrbitCamera
class HeightCamera(OriginalCamera):
    def __init__(self,*args,**kwargs):
        kwargs['height']=a.camera_height
        super().__init__(*args,**kwargs)
camera.OrbitCamera=HeightCamera
print(f'Virtual camera height override: {a.camera_height} m',flush=True)
sys.argv=[str(root/'work/scripts/run_p0.py'),*rest]
runpy.run_path(sys.argv[0],run_name='__main__')
