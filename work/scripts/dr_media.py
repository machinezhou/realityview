"""Export and verify unedited, index-synchronized 10 Hz videos."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--input',type=Path,default=Path('upstream/driverender_161/realityview/examples/argoverse2/161'))
args=parser.parse_args()
folder=args.output
source=args.input
generated,=list(folder.glob('*/generated.mp4'))
paths=sorted((source/'frames_pc').glob('*.png'))
count=len(paths)
assert [int(p.stem) for p in paths]==list(range(count))
with np.load(source/'masks.npz') as z:
    n,h,w=z['shape']
    assert (n,h,w)==(count,480,832)
    info={k:np.unpackbits(z[k],count=int(n*h*w)).reshape(n,-1).mean(1).tolist() for k in ['alpha','dynamic']}
info['source_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths,source/'masks.npz',source/'camera_pose.npz']}
ff=['ffmpeg','-v','error','-nostdin','-n']
pc=folder/'projection.mp4'
pair=folder/'comparison.mp4'
settings=['-c:v','libx264','-preset','veryfast','-crf','14','-pix_fmt','yuv420p','-threads','5','-movflags','+faststart']
images=['-framerate','10','-i',str(source/'frames_pc/%04d.png')]
subprocess.run([*ff,*images,*settings,str(pc)],check=True)
subprocess.run([*ff,*images,'-i',str(generated),'-filter_complex','[0:v][1:v]hstack=inputs=2:shortest=1',*settings,str(pair)],check=True)
for v in [pc,generated,pair]:
    stamps=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
              'frame=best_effort_timestamp_time','-of','json',str(v)])
    pts=[float(x['best_effort_timestamp_time']) for x in json.loads(stamps)['frames']]
    assert len(pts)==count and np.allclose(np.array(pts),np.arange(count)/10)
    info[v.name]=dict(frames=len(pts),sha256=hashlib.sha256(v.read_bytes()).hexdigest(),bytes=v.stat().st_size)
with (folder/'video.json').open('x') as f:
    json.dump(info,f,indent=2)
