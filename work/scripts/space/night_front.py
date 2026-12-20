"""Check near-ground reuse in the shadow of a measured vertical foreground.

The first returns in a low camera cannot establish that the region directly
behind them is empty when viewed from above. A contiguous shadow along a
Follow ray is a reason to abstain, never a source of colour or an object ID.
"""
import os
from numba import njit,prange
from common import np,BASE,N,file_at,verify,digest,freeze,camera
from environment import STUDY,grid_for,rig_table
from night_scene import ledger,OLD
from roadview import setup_view
from night_policy import sample
from recover_samples import isolated


@njit(cache=True,parallel=True)
def shadow(flat,grid,eye,ground,cams,dist,visual,compact=2):
    out = np.zeros(len(flat),np.uint8)
    for n in prange(len(flat)):
        i = flat[n]
        dx,dy,dz = grid[i]
        if dz>=-.1:
            continue
        run = 0
        for k in range(11):
            height = ground+.43+k*.32
            along = (height-eye[2])/dz
            x,y = eye[0]+along*dx,eye[1]+along*dy
            if abs(x)<2.65 and abs(y)<1.2:
                run = 0
                continue
            covered,clear = False,False
            for j in range(4):
                key,r = sample(cams[j],x,y,height,False)
                if key<0 or r<.25:
                    continue
                v,u = key//768,key%768
                s = dist[j,v,u]
                if not .25<s<=120.:
                    continue
                tol = .10 + r*(.03 if visual else .006)
                if s>r+tol:
                    clear = True
                    continue
                if r-s>4.8+tol:
                    continue
                # Reject hits inside the ego envelope, including inward-facing
                # rays of the side lenses. Ground alone never votes foreground.
                a = s/r
                px = (1-a)*cams[j,0,3]+a*x
                py = (1-a)*cams[j,1,3]+a*y
                ph = (1-a)*cams[j,2,3]+a*height
                if (abs(px)<2.65 and abs(py)<1.2) or ph<ground+.32:
                    continue
                if compact:
                    # Reuse the longitudinal and lateral extents of the volume
                    # model. A vehicle's length is not its broadside thickness.
                    # Bound the displacement behind the *measured* face in
                    # vehicle coordinates, regardless of which lens saw it.
                    if (compact==1 and abs(x-px)>3.6+tol) or abs(y-py)>1.65+tol:
                        continue
                covered = True
            run = run+1 if covered and not clear else 0
            out[n] = max(out[n],run)
    return out


def run():
    isolated()
    visual = (BASE/'clean').is_dir()
    path = BASE/('clean' if visual else 'checked')
    compact = int(os.environ.get('NIGHT_COMPACT',0))
    prefix = ('front','extent','lateral')[compact]
    output = BASE/(prefix if visual else prefix+'_reference')
    if compact:
        baseline = BASE/('front' if visual else 'front_reference')
        assert verify(baseline)['prior']==digest(path/'frozen.json')
        if compact==2:
            short = BASE/('extent' if visual else 'extent_reference')
            assert verify(short)['prior']==digest(path/'frozen.json')
    meta = verify(path)
    assert meta['visual']==visual
    for name in (*OLD,'road_checked'):
        verify(STUDY/name)
    sources = verify(STUDY/'roadview')['source_range']
    rig = camera()
    eye = setup_view(rig,8)[:3,3]
    ground = eye[2]-6
    vec,_ = rig_table(rig)
    grid = grid_for(rig).reshape(-1,3)
    stats = np.zeros(4,'int64')
    for t in range(N):
        p = BASE/f'distance/{t:03d}.npy'
        assert digest(p)==sources[t]
        d = np.load(p)
        z,key,age,_,_,_ = ledger(t,d,vec,rig,setup_view(rig,8))
        with np.load(file_at(path,t)) as a:
            f,drop,status = a['added'],a['removed'],a['status']
            change = {k:a[k] for k in ('owner','age','z')}
            key.flat[drop] = -1
            key.flat[f],z.flat[f],age.flat[f] = change['owner'],change['z'],change['age']
            current = a['current']
        heights = eye[2]+z.ravel()*grid[:,2]
        low = (key.ravel()>=0)&(abs(heights-ground)<.48)
        # Same-time observations in the frozen original renderer are protected.
        new = np.zeros(key.size,bool)
        new[f] = True
        flat = np.flatnonzero(low&(new|(age.ravel()>0))).astype('i')
        scores = shadow(flat,grid,eye,ground,rig['mounts'],d,visual,compact)
        bad = scores>=np.where(age.flat[flat]>0,2,3)
        lost = flat[bad]
        if compact:
            with np.load(file_at(baseline,t)) as coarse:
                assert np.isin(lost,coarse['blocked']).all()
        if compact==2:
            with np.load(file_at(short,t)) as earlier:
                assert np.isin(earlier['blocked'],lost).all()
        keep = ~np.isin(f,lost)
        old = lost[~new[lost]]
        removed = np.concatenate([drop,old])
        assert len(np.unique(removed))==len(removed)
        status.flat[lost] = 9
        np.savez(file_at(output,t),added=f[keep],removed=removed,status=status,current=current,
                 blocked=lost,levels=scores[bad],**{k:v[keep] for k,v in change.items()})
        stats += [len(flat),len(old),int((~keep).sum()),int((age.flat[lost]>0).sum())]
    freeze(output,compact=compact,visual=visual,lookahead=0,prior=digest(path/'frozen.json'),counts=stats.tolist())
    print('checked, prior withheld, additions withheld, historical withheld',stats)


if __name__=='__main__':
    run()
