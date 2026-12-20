"""Source-only counterfactual for the frozen native renderer. No target data."""
from pathlib import Path

from numba import njit

from common import (BASE, N, ROOT, camera, digest, file_at, frame, isolate, np,
                    rays, save, verify)
from synthetic import setup
from surface import points

OUTPUT = BASE/'study/line_probe'


@njit(cache=True)
def blocked_triangles(uvz, distance, height, width, holes):
    """Identify pixels covered if only the range jump gate were bypassed near ground.

    No colour writes. Record the three vertices, expected depth and span of the
    closest rejected triangle. Keep both other gates of surface.triangles intact.
    """
    h,w = holes.shape
    ids = np.full((h,w,3),-1,np.int32)
    depths = np.zeros((h,w),np.float32)
    for a in range(len(distance)-width-1):
        b = a+width+1
        if (uvz[a,2]<=0 or uvz[b,2]<=0 or a%width==width-1 or
                a//width%width==width-1 or abs(height[a])>.20 or abs(height[b])>.20):
            continue
        for c in (a+1,a+width):
            if uvz[c,2]<=0 or abs(height[c])>.20:
                continue
            near = min(distance[a],distance[b],distance[c])
            if max(distance[a],distance[b],distance[c])-near <= .025+.045*near:
                continue
            ax,ay,az = uvz[a]
            bx,by,bz = uvz[b]
            cx,cy,cz = uvz[c]
            x0 = max(0,int(np.ceil(min(ax,bx,cx))))
            x1 = min(w-1,int(np.floor(max(ax,bx,cx))))
            y0 = max(0,int(np.ceil(min(ay,by,cy))))
            y1 = min(h-1,int(np.floor(max(ay,by,cy))))
            if x0>x1 or y0>y1 or x1-x0>18 or y1-y0>18:
                continue
            det = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
            if abs(det)<1e-6:
                continue
            for y in range(y0,y1+1):
                for x in range(x0,x1+1):
                    if not holes[y,x]:
                        continue
                    wa = ((by-cy)*(x-cx)+(cx-bx)*(y-cy))/det
                    wb = ((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/det
                    wc = 1-wa-wb
                    if min(wa,wb,wc)<-1e-5:
                        continue
                    z = 1/(wa/az+wb/bz+wc/cz)
                    if depths[y,x]==0 or z<depths[y,x]:
                        depths[y,x] = z
                        ids[y,x,0],ids[y,x,1],ids[y,x,2] = a,b,c
    return ids,depths


def run():
    isolate()
    rig = camera()
    target = rig['mid']
    verify(BASE/'study/native')
    (vec,offsets),_,_,_ = setup(rig)
    uv,_ = rays()
    alt = np.stack([uv@m[2,:3] for m in rig['mounts']])
    ground = target[2,3]-6
    OUTPUT.mkdir()
    rows = []
    for t in range(N):
        ranges = np.load(BASE/f'distance/{t:03d}.npy')
        z = rig['mounts'][:,2,3,None,None]-ground+alt*ranges
        uvz = points(ranges.ravel(),vec,offsets,rig['mid_k'],832,480,np.empty(0,'f'))
        with np.load(file_at(BASE/'study/native',t)) as a:
            missing = a['owner']<0
        ids,depth = blocked_triangles(uvz,ranges.ravel(),z.ravel(),768,missing)
        keep = depth>0
        assert not np.any(keep&~missing)
        f = file_at(OUTPUT,t)
        np.savez(f,flat=np.flatnonzero(keep).astype('i'),ids=ids[keep],depth=depth[keep])
        rows.append(digest(f))
    save(OUTPUT/'index.json',dict(hashes=rows,script=digest(Path(__file__)),grid=768,
        base=digest(BASE/'study/native/frozen.json'),surface=digest(Path(__file__).with_name('surface.py'))))
    print('Finished source-only rejection trace',len(rows))


if __name__=='__main__':
    run()
