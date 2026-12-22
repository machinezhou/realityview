"""Secondary road hypothesis for the level rig. RGB plane transfer and swept footprint."""
import math
from numba import njit, prange
from angles import project, gray
from evidence import viewpoints
from yaw import relative
from shared import *


@njit(cache=True)
def traversed(p, transforms):
    # Conservative interior of the vehicle footprint. Its support is limited
    # to the level-motion calibration; this does not apply to unconstrained rigs.
    for m in transforms:
        x,y = p[0]-m[0,3],p[1]-m[1,3]
        longitudinal = m[0,0]*x + m[1,0]*y
        lateral = m[0,1]*x + m[1,1]*y
        if abs(lateral) < .80 and abs(longitudinal) < 1.55:
            return True
    return False


@njit(cache=True)
def cost(t,h,k,cam,j,eye,height,lift,vec,images):
    error = bias = total = sq = 0.
    for dy in (-2,0,2):
        for dx in (-2,0,2):
            q = k+dy*768+dx
            a,b,c = vec[q]
            if c >= -.02:
                return 1000.
            r = (lift-height)/c
            u,v,d = project(cam,eye[0]+a*r,eye[1]+b*r,eye[2]+c*r)
            if d < .25:
                return 1000.
            value = float(images[t,q])
            delta = value-gray(images[t-h],j,u,v)
            bias += delta
            error += delta*delta
            total += value
            sq += value*value
    if sq/9-(total/9)**2 < 9.:
        return 1000.
    return math.sqrt(max(0.,error/9-.60*(bias/9)**2))


@njit(cache=True, parallel=True)
def classify(t,points,prior,vec,eyes,ground,tx,cams,ages,images):
    signals = np.zeros(len(points),np.int8)
    for i in prange(len(points)):
        k = points[i]
        v = vec[k]
        eye = eyes[k//PIX]
        H = eye[2]-ground
        plane = eye - v*(H/v[2])
        lift = H + prior[k]*v[2]
        inside = traversed(plane,tx)
        # Test the raw surface against the datum on other actual photographs.
        # A near-zero difference cannot identify two planes.
        if abs(lift)<.012:
            if inside:
                signals[i] = 1
            continue
        wins = losses = 0
        raw = eye + v*prior[k]
        for h in ages:
            best = 1.e9
            lens = -1
            for j in range(4):
                cam = cams[h,j]
                u,w,r = project(cam,plane[0],plane[1],plane[2])
                if r < .25:
                    continue
                x,y,s = project(cam,raw[0],raw[1],raw[2])
                if s < .25 or (u-x)**2+(w-y)**2 < 1.5**2:
                    continue
                radial = (u-383.5)**2+(w-383.5)**2
                if radial < best:
                    best, lens = radial,j
            if lens < 0:
                continue
            a = cost(t,h,k,cams[h,lens],lens,eye,H,0.,vec,images)
            b = cost(t,h,k,cams[h,lens],lens,eye,H,lift,vec,images)
            if max(a,b)>=1000 or min(a,b)>12. or abs(a-b)<max(2.,.3*max(a,b)):
                continue
            if a < b:
                wins += 1
            else:
                losses += 1
        if losses>=2 and losses>wins:
            signals[i] = -1
        elif inside and not losses:
            signals[i] = 1
        elif wins>=2 and wins>=2*losses+1:
            signals[i] = 2
    return signals


@njit(cache=True, parallel=True)
def extend(keys,d,heights,colors,signals,plane):
    result = d.copy()
    why = np.zeros(len(keys),np.uint8)
    for i in prange(len(keys)):
        k = keys[i]
        if signals[k]<0:
            continue
        # Only transfer inside a short connected patch. A step, a colour
        # boundary, or evidence for another height interrupts the transfer.
        yes = no = 0
        for y in range(-8,9):
            for x in range(-8,9):
                p = k+y*768+x
                if signals[p] == 0:
                    continue
                ok = True
                steps = max(abs(x),abs(y))
                for j in range(1,steps+1):
                    q = k+round(y*j/steps)*768+round(x*j/steps)
                    if abs(heights[q]-heights[k]) > .040 or abs(float(colors[q])-float(colors[k]))>26:
                        ok = False
                        break
                if ok:
                    if signals[p]>0:
                        yes += 1
                    else:
                        no += 1
        if no == 0 and (signals[k]>0 or yes>=4):
            why[i] = 1 if signals[k]==1 else 2 if signals[k]==2 else 3
            result[k] = plane[k]
    return result,why


def main():
    s = Session("contact.py","supplement.py","evidence.py","../interval/angles.py")
    orig = s.prior("local")
    eyes = s.rig["mounts"][:,:3,3].astype("d")
    ground = float(s.rig["mid"][2,3]-6)
    H = (eyes[:,2]-ground)[:,None,None]
    plane = (H/np.maximum(1e-4,-s.v[...,2])).astype("f")
    grid = np.zeros(plane.shape,bool)
    grid[:,8:-8:4,8:-8:4] = True
    interior = np.zeros_like(grid)
    interior[:,8:-8,8:-8] = True
    images = np.empty((N,4*PIX),"B")
    for t in range(N):
        d = distance("local",orig,t)
        images[t] = cv.cvtColor(frame(t).reshape(-1,768,3),cv.COLOR_BGR2GRAY).ravel()
        heights = (H+s.v[...,2]*d).astype("f")
        raw = (d>.25) & (plane<20) & (abs(heights)<.15*H)
        contiguous = np.stack([cv.boxFilter(a.astype("f"),-1,(11,11))>.91 for a in raw])
        eligible = raw & contiguous & interior & (abs(d-plane)>.002)
        tx = relative(s.poses.astype("d"),t,np.arange(min(50,t)+1))
        cams = tx[:,None] @ s.rig["mounts"]
        ages = viewpoints(cams,(2,5,9,14,20,28,37,48),.55)
        points = np.flatnonzero(grid & eligible).astype("i")
        votes = classify(t,points,d.ravel(),s.v.reshape(-1,3),eyes,ground,tx,cams,ages,images)
        signals = np.zeros_like(d,dtype="i1")
        signals.flat[points] = votes
        keys = np.flatnonzero(eligible).astype("i")
        out,why = extend(keys,d.ravel(),heights.ravel(),images[t],signals.ravel(),plane.ravel())
        updated = out.reshape(d.shape)
        assert np.array_equal(updated>0,d>0) and not np.any((d!=updated)&~eligible)
        path = file_at(OUT,t)
        np.savez_compressed(path,points=points,votes=votes,keys=keys[why>0],why=why[why>0])
        s.write(t,updated,changed=int((updated!=d).sum()),trace=digest(path),
                counts=np.bincount(why,minlength=4).tolist(),ages=ages.tolist())
    s.finish()


if __name__=="__main__":
    main()
