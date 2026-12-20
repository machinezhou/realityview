"""Check projected occlusion candidates after all source-only geometry is sealed."""
import sys
import cv2
import numpy as np
from paired_assess import frames, masks, pack, TRUCK, SEDAN
from paired_common import OUT, N, digest, save, meta, Video


def run(mode):
    folder = OUT/('volume_'+mode)
    log = meta(folder/'summary.json')
    video = Video(folder/'review.mp4',1664,1048)
    rows = []
    for t,gt,z,ok,sid,cls in frames(log['source']):
        regions = masks(gt)
        file = folder/f'{t:03d}.npz'
        assert digest(file)==log['rows'][t]['sha256']
        with np.load(file) as data:
            occupied = data['idx']>=0
            proposed = data['z']
        tol = np.maximum(.20,.02*gt['z'])
        through = ok&((z-gt['z'])>tol)&(sid!=gt['id'])
        same = ok&(abs(z-gt['z'])<=tol)&(sid==gt['id'])
        foreground = regions['truck']|regions['sedan']
        danger = through&foreground
        row = dict(t=t)
        for key in ('truck','sedan','road','scene'):
            roi = regions[key]
            row[key] = pack(dict(pixels=roi,candidates=roi&occupied,holes=roi&~ok,filled=roi&occupied&~ok,
                              wrong=roi&through,avoided=roi&through&occupied,correct=roi&same,
                              lost=roi&same&occupied,removed=roi&occupied&ok,
                              near=roi&occupied&(abs(proposed-gt['z'])<=tol)))
        row['all'] = pack(dict(candidate=occupied,background=occupied&~foreground,inside=occupied&foreground,
                           before=danger,after=danger&~occupied,road=occupied&regions['road']))
        rows.append(row)
        prefix = 'mid_' if mode=='tangent' else 'mid_'+mode+'_'
        name = f'frames_pc/{t:04d}.png'
        img = cv2.imread(str(OUT/log['source']/name))
        overlay = (gt['bgr']*.42).astype('uint8')
        overlay[danger&~occupied] = (43,53,250)
        overlay[danger&occupied] = (50,216,80)
        overlay[occupied&~foreground] = (0,191,246)
        overlay[occupied&foreground&~ok] = (245,192,57)
        if mode in ('fixed','scripted'):
            guess = img.copy()
            guess[occupied] = (140,200,210)
        else:
            guess = cv2.imread(str(OUT/(prefix+'guess')/name))
        cue = 'Candidate only    /    ' if mode in ('fixed','scripted') else 'Foreground colour cue    /    '
        panel = np.full((1048,1664,3),(34,25,18),np.uint8)
        for i,(view,title) in enumerate([(gt['bgr'],'CARLA    /    evaluation only'),(img,'Input projection'),
                     (overlay,'Red: missed   Green: removed   Cyan: holes   Gold: spill'),(guess,cue+mode)]):
            x,y = i%2*832,i//2*524
            panel[y+44:y+524,x:x+832] = view
            cv2.putText(panel,title,(x+14,y+29),0,.66,(220,237,247),1,cv2.LINE_AA)
            cv2.putText(panel,f'{t:03d}',(x+756,y+29),0,.71,(223,236,239),1,cv2.LINE_AA)
        video.write(panel)
    summary = {}
    for key in ['truck','sedan','road','scene','all']:
        group = TRUCK if key=='truck' else SEDAN if key=='sedan' else range(N)
        summary[key] = {k:sum(rows[t][key][k] for t in group) for k in rows[0][key]}
    print(mode,summary['truck'],summary['sedan'],summary['all'])
    save(folder/'audit.json',dict(sha256=video.finish(),summary=summary,rows=rows))


if __name__=='__main__':
    for label in sys.argv[1:]:
        run(label)
