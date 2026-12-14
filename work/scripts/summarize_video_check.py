"""Summarize upstream flow residuals by timeline and export labeled evidence frames."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('out');a=p.parse_args()
r=Path(a.run);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
m=np.load(r/'flicker/flow_maps.npy').astype(np.float32);cap=cv2.VideoCapture(str(r/'demo.mp4'));fps=cap.get(cv2.CAP_PROP_FPS)
t=(np.arange(len(m))+1)/fps
summary={}
for name,lo,hi in [('all',0,10),('startup',0,1),('seconds_1_to_3',1,3),('seconds_3_to_6_5',3,6.5),('seconds_6_5_to_8_5',6.5,8.5),('seconds_8_5_to_10',8.5,10)]:
 v=m[(t>=lo)&(t<hi)];h=v.shape[1]
 summary[name]={'frames':len(v),'mean_residual':float(v.mean()),'far_pct_gt10':float((v[:,:h//2]>10).mean()*100),'near_pct_gt10':float((v[:,h//2:]>10).mean()*100),'pct_gt20':float((v>20).mean()*100)}
scores=(m>10).mean((1,2))*100
summary['largest_residual_frames']=[{'frame':int(i+1),'seconds':float(t[i]),'pct_gt10':float(scores[i])} for i in np.argsort(scores)[-10:][::-1]]
(out/'popping.json').write_text(json.dumps(summary,indent=2)+'\n')
frames=[]
for i in [0,20,40,60,80,100,120,140,160,180,199]:
 cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,f=cap.read()
 if not ok:raise RuntimeError(i)
 f=cv2.resize(f[:810,:1440],(480,270));cv2.rectangle(f,(0,0),(180,30),(0,0,0),-1);cv2.putText(f,f'{i/fps:.2f}s / f{i}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1);frames.append(f)
frames.append(np.zeros_like(frames[0]));cv2.imwrite(str(out/'overview.jpg'),np.vstack([np.hstack(frames[i:i+3]) for i in range(0,12,3)]))
print(json.dumps(summary,indent=2))
