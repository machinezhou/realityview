"""Check decoded master pixels, colour jumps at source changes and a wrong-view control."""
from collections import Counter
from common import np,cv,BASE,N,SIZE,camera,verify,meta,save,frame,file_at,digest
from assess import SRC
from paired_environment import read_gt
from paired_assess import masks


def check(path,arm):
    totals = Counter()
    verify(path)
    cur = BASE/('study' if arm=='native' else 'depth')/arm
    verify(cur)
    hashes = meta(SRC/'labels.json')['frame_hashes']
    for t in range(N):
        gt = read_gt(t,hashes)
        with np.load(file_at(cur,t)) as a,np.load(file_at(path,t)) as f:
            v,p = f['votes'],a['owner']
            eligible = (p>=0)&((v&1)>0)&((v&4)==0)
            z = a['z']
        cams = p//(SIZE*SIZE)
        src = frame(t)
        bgr = src.reshape(-1,3)[p]
        lens,u,vv = np.unravel_index(p[eligible],src.shape[:3])
        np.testing.assert_array_equal(bgr[eligible],src[lens,u,vv])
        with np.load(file_at(SRC/'source_truth',t)) as a:
            match = (a['instance'].ravel()[p]==gt['id'])&(abs(z-gt['z'])<=np.maximum(.2,.02*gt['z']))
        valid = masks(gt)['scene']&match&eligible
        actual = bgr.astype('i')-gt['bgr']
        control = src.reshape(4,-1,3)[(cams+1)%4,p%(SIZE*SIZE)].astype('i')-gt['bgr']
        totals.update(n=int(valid.sum()),error=int(abs(actual[valid]).sum()),
                      wrong_lens=int(abs(control[valid]).sum()))
        for axis in (0,1):
            close = abs(np.diff(gt['z'],axis=axis))<.15
            equal = np.diff(gt['id'],axis=axis)==0
            same = close&equal&~np.diff(valid,axis=axis)&np.take(valid,range(close.shape[axis]),axis=axis)
            seam = same&(np.diff(cams,axis=axis)!=0)
            adjacent = same&~seam
            error = abs(np.diff(actual,axis=axis)).sum(-1)
            totals.update(seams=int(seam.sum()),jump=int(error[seam].sum()),
                          inside=int(adjacent.sum()),in_jump=int(error[adjacent].sum()))
    print(arm,dict(totals),[round(totals[a]/(3*totals[b]),3) for a,b in
            [('error','n'),('wrong_lens','n'),('jump','seams'),('in_jump','inside')]],flush=True)
    return totals


camera()
save(BASE/'seams.json',dict(native=check(BASE/'study/native5','native'),
                            visual=check(BASE/'product/visual5','visual')))
