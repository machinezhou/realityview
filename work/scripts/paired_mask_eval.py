"""Mask scoring and source-view verification on common physical rays."""
import numpy as np
import cv2
from paired_common import N, OUT, Video, save, rays
from paired_mask_io import projected, lens_lookup


def review():
    valid = lens_lookup()>=0
    _,all_rays = rays()
    cap = Video(OUT/'motion_audit.mp4',1536,846)
    rows = []
    for t in range(N):
        with np.load(OUT/f'source_truth/{t:03d}.npz') as d:
            cls,distance = d['category'],d['d']
        regions = {'truck':cls==15,'sedan':(cls==14)&(distance>.5)}
        target = regions['truck']|regions['sedan']
        sample = dict(t=t)
        strip = np.full((846,1536,3),(25,21,15),np.uint8)
        images = np.load(OUT/f'lenses/{t:03d}.npy')
        for j,mode in enumerate(['lens','tangent']):
            seg = projected(mode,t)
            common = (distance>.5)&valid[None]
            row = dict(outside=int((seg&common&~target).sum()),all_positive=int((seg&common).sum()))
            for key,m in regions.items():
                row[key+'_all'] = int(m.sum())
                row[key+'_pixels'] = int((common&m).sum())
                row[key+'_hit'] = int((seg&common&m).sum())
            sample[mode] = row
            for c,bgr in enumerate(images):
                x,y = c*384,j*423
                img = cv2.resize(bgr,(384,384),interpolation=cv2.INTER_AREA)
                fg = cv2.resize(seg[c].astype('uint8'),(384,384),interpolation=cv2.INTER_NEAREST)>0
                img[fg] = (.65*img[fg]+np.array([87,83,6])).astype('uint8')
                labels = cv2.resize(target[c].astype('uint8'),(384,384),interpolation=cv2.INTER_NEAREST)
                outline,_ = cv2.findContours(labels,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img,outline,-1,(0,205,255),1,cv2.LINE_AA)
                strip[y+39:y+423,x:x+384] = img
                title = (['Fisheye','Tangent'][j]+'    '+['front','rear','left','right'][c]+f'   {t:03d}')
                cv2.putText(strip,title,(x+20,y+27),0,.70,(228,239,249),1,cv2.LINE_AA)
        cap.write(strip)
        rows.append(sample)
    result = {mode:{key:sum(r[mode][key] for r in rows) for key in rows[0][mode]} for mode in ['lens','tangent']}
    print(result)
    save(OUT/'motion_audit.json',dict(sha256=cap.finish(),summary=result,frames=rows,
                                      angle_ratio=float(valid.sum()/all_rays.sum())))


if __name__=='__main__':
    review()
