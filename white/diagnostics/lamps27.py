"""Fixed camera signal response check. A response alone does not authorize optical targets."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageDraw
from collect24 import read,write,digest

def check(root,out):
    ref=read(root/'catalog.json')['vehicles']
    rows={}
    sheet=Image.new('RGB',(1000,((len(ref)+3)//4)*140))
    draw=ImageDraw.Draw(sheet)
    for i,(name,info) in enumerate(ref.items()):
        if name.startswith('walker'):
            continue
        old='prior' in info
        label=Path(info['prior']) if old else root/(name+'.json')
        payload=label.with_suffix('.npy')
        assert digest(label if old else payload)==info['calibration']
        states=np.array(read(label)['states'])
        x=np.load(payload,mmap_mode='r')
        if old:
            x=x[:,0]
        assert len(states)==len(x) and np.all(np.diff(states[:,0])==1)
        X=i%4*250
        Y=i//4*140
        sheet.paste(Image.fromarray(x[7]).resize((248,124)),(X,Y))
        draw.text((X,Y+123),name,fill='white')
        # Count stable brightening under the requested channel vs the unlit lead-in.
        area=x[:,40:280,95:545].astype('i2')
        baseline=np.max(area[4:10],axis=0)
        response=[]
        for time,ch,side in [(17,0,None),(35,1,0),(62,1,1)]:
            selected=states[:,1]==states[time,1]
            diff=np.max(area[selected,:,:,ch],axis=0)-baseline[:,:,ch]
            if side is not None:
                diff=np.split(diff,2,axis=1)[side]
            response.append(int(np.count_nonzero(diff>60)))
        rows[name]=dict(response=response,readback_error=int((states[:,1]!=states[:,2]).sum()),
                        payload=digest(payload),size=info['size'],base=info['base'])
        print(name,response,rows[name]['readback_error'])
    sheet.save(out/'witness.jpg',quality=94)
    write(out/'lamps.json',dict(rows=rows,source=digest(Path(__file__)),catalog=digest(root/'catalog.json')))

if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
