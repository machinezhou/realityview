"""Independent image diagnostics. Outputs remain on evaluation side."""
from pathlib import Path
import sys,subprocess
import numpy as np
from PIL import Image,ImageDraw
from pair import load,save

def inspect(d):
    src=Path(load(d/'manifest.json')['source'])
    frames=[]
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x540',
        '-r','10','-i','-','-c:v','libx264','-threads','3','-crf','13','-pix_fmt','yuv420p',str(d/'lights.mp4')],stdin=subprocess.PIPE)
    try:
        for i in range(100):
            stem=f'{i:03}'
            gt=np.load(src/(stem+'_gt.npy'))
            fish=np.load(src/(stem+'_fish.npy'),mmap_mode='r')
            lamps=np.load(src/(stem+'_witness.npy'))
            labels=load(src/(stem+'_optical2.json'))['actors']
            cmd=load(src/(stem+'_labels.json'))['request']
            with np.load(d/'input'/(stem+'.npz')) as g:
                mask=g['attributes'][:,:,1]>0
                valid=g['attributes'][:,:,3]&4
                assert (mask==(valid!=0)).all()
                assert np.array_equal(mask,g['attributes'][:,:,2]>0)
                inst=g['instance']
            # Compare painted rows with independent road-color detection in a
            # fixed near-field window, including the gaps between dashes.
            r,green,b=gt.astype('i2').transpose(2,0,1)
            yellow=(r>100)&(green>75)&(green-b>45)&(r-b>70)
            roi=np.s_[360:720,400:605]
            paint=yellow[roi].sum(1)>=2
            line=mask[roi].sum(1)>=2
            frames.append([int((paint&line).sum()),int((paint&~line).sum()),int((~paint&line).sum())])
            im=Image.new('RGB',(960,540),(15,22,31))
            draw=ImageDraw.Draw(im)
            for j,(label,request,crop) in enumerate(zip(labels,cmd,lamps)):
                y=180*j
                s='  '.join(f'{k} {int(c)}/{int(v) if v is not None else "?"}' for k,c,v in zip('BLR',request,label['state']))
                draw.text((12,y+7),f'{src.name} {i:02}    car {j}   request / optical    '+s,fill='white')
                im.paste(Image.fromarray(crop).resize((560,120)),(8,y+32))
                rows,cols=np.where(inst==j+1)
                if len(rows):
                    x,y0=round(cols.mean()),round(rows.mean())
                    view=Image.fromarray(gt).crop((x-90,y0-65,x+90,y0+65))
                    im.paste(view.resize((216,156)),(580,y+10))
            if len(lamps)<3:
                im.paste(Image.fromarray(fish[0]).resize((180,180)),(775,360))
            draw.text((804,18),'Target RGB at left\n\nB  brake\nL  left\nR  right\n?  uncertain\n\n0  ego',fill='white')
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        assert proc.wait()==0
    save(d/'paint_rows.json',frames)
    if src.name=='straight':
        hit,miss,extra=np.sum(frames,0)
        print('straight near rows intersection, image only, geometry only:',hit,miss,extra)

if __name__=='__main__':
    for p in sys.argv[1:]:inspect(Path(p))
