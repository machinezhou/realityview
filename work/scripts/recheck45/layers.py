"""Choose the visible surface before choosing a photograph. Positive corroboration only."""
import numpy as np
from numba import njit
from night_policy import sample, diff
from env_recheck import change
P=768*768


@njit(cache=True)
def compare_patch(cam, p, r, key, home, axis, t, images, h, j, at):
    # Compare local structure on the original ray, rotating the patch with the rig.
    # No predicted distance in the witness camera enters this comparison.
    a=images[t-h,key]
    b=images[t-at,j*P+p]
    if diff(a,b)>60:
        return 0.
    k=key%P
    if not (3<=k%768<765 and 3<=k//768<765):
        return 0.
    sa=sb=aa=bb=ab=0.
    for off in (0,-2,2,-1536,1536,-1538,-1534,1534,1538):
        v=axis[key+off]
        x=home[0,3]+r*(home[0,0]*v[0]+home[0,1]*v[1]+home[0,2]*v[2])
        y=home[1,3]+r*(home[1,0]*v[0]+home[1,1]*v[1]+home[1,2]*v[2])
        z=home[2,3]+r*(home[2,0]*v[0]+home[2,1]*v[1]+home[2,2]*v[2])
        ix,_=sample(cam,x,y,z,False)
        if ix<0:
            return 0.
        u=images[t-h,key+off]
        w=images[t-at,j*P+ix]
        c=(float(u[0])+2.*u[1]+u[2])*.25
        e=(float(w[0])+2.*w[1]+w[2])*.25
        sa+=c;sb+=e;aa+=c*c;bb+=e*e;ab+=c*e
    aa-=sa*sa/9
    bb-=sb*sb/9
    if min(aa,bb)<9*5**2:
        return 0.
    return max(0.,(ab-sa*sb/9)/np.sqrt(aa*bb))


@njit(cache=True)
def check_appearance(t,h,k,other,other_key,lags,other_lags,cams,axis,images,r,ages):
    home=cams[h,k//P]
    v=axis[k]
    ray=home[:3,:3].copy()@v
    pt=home[:3,3]+r*ray
    best=0.
    current=0.
    last=1.e6
    for at in ages:
        if at>t:
            continue
        # Identical eligible epochs for both candidates, including already-used
        # observations that supported their respective source measurements.
        if abs(at-h)<2 or (abs(at-other)<2 and at!=0):
            continue
        if at==h+lags[0] or at==h+lags[1] or (at>0 and (at==other+other_lags[0] or at==other+other_lags[1])):
            continue
        for j in range(4):
            if at==other and (j==other_key//P or (other_lags[0]==0 and j==other_lags[2])):
                continue
            cam=cams[at,j]
            p,s=sample(cam,pt[0],pt[1],pt[2],False)
            if p<0 or not .25<s<=120:
                continue
            vec=pt-cam[:3,3]
            co=np.dot(ray,vec)/s
            if co<.50 or co>.99955:
                continue
            score=compare_patch(cam,p,r,k,home,axis,t,images,h,j,at)
            if score>.80:
                if at!=other:
                    best=max(best,score)
                if at==0:
                    current=max(current,score)
                last=min(last,at)
    return best,current,last


@njit(cache=True)
def invalid(old, fitted, held, sigma, other_sigma, shift, direct):
    # The corrected point has to leave this pixel, not just shift along its ray.
    return (direct and shift>1.5 and abs(old-fitted)>4*sigma and
            abs(old-held)>4*other_sigma and abs(fitted-held)<1.25*max(sigma,other_sigma))


@njit(cache=True)
def admissible(old_z,z,tol,bad,guard,confirmed_current,now,quality,old_quality):
    # 1 = nearer surface, 2 = deeper, 3 = same; 0 = insufficient evidence.
    if guard or quality<=0:
        return 0
    if z>old_z+tol:
        return 2 if bad and now else 0
    if z<old_z-tol:
        return 1 if now else 0
    if bad:
        return 3 if now else 0
    if confirmed_current or old_quality+.15>=quality or abs(old_z-z)>.06+.013*old_z:
        return 0
    return 3


@njit(cache=True)
def choose(depth,sigma,quality,age,key):
    # Establish front layer before ranking image quality. Resolve ties without
    # using arrival order. Duplicating an exposure does not change the result.
    edge=1.e9
    for i in range(len(depth)):
        if quality[i]>0:
            edge=min(edge,depth[i]+sigma[i])
    win=-1
    for i in range(len(depth)):
        if quality[i]<=0 or depth[i]-sigma[i]>edge:
            continue
        if win<0 or quality[i]>quality[win] or (quality[i]==quality[win] and
                (age[i]<age[win] or (age[i]==age[win] and key[i]<key[win]))):
            win=i
    return win


@njit(cache=True)
def inspect_pairs(t, f, keys, ages, z, sigma, offsets, old_key, old_age, old_z,
                  bad, first, grid, eye, motion, cams, axis, cam_dist, images, lookup, pairs, checks):
    score=np.zeros(len(f),np.float32)
    mode=np.zeros(len(f),np.uint8)
    support=np.zeros((len(f),4),np.float32)
    for i in range(len(f)):
        p=f[i]
        h=int(ages[i])
        k=keys[i]
        a=int(old_age[p])
        b=old_key[p]
        if (h==a and b==k) or offsets[i]>.4:
            continue
        x=eye+grid[p]*z[i]
        near=eye+grid[p]*old_z[p]
        block=(.18<x[2]<4.2 and change(motion[t],x[0],x[1])) or (.18<near[2]<4.2 and change(motion[t],near[0],near[1]))
        if block or abs(x[2]-(eye[2]-6))<.48:
            continue
        # Do not look through a third, closer occupied layer. A voxel alone
        # can suspend a replacement but never invalidate the original.
        if first[p]>0 and first[p]+.5+.05*min(z[i],old_z[p])<min(z[i],old_z[p]):
            continue
        new_id=lookup[t-h,k]
        old_id=lookup[t-a,b]
        lag=pairs[new_id]
        original=pairs[old_id]
        new_r=cam_dist[t-h,k]
        old_r=cam_dist[t-a,b]
        if old_r<=.25 or new_r<=.25:
            continue
        match,now,recent=check_appearance(t,h,k,a,b,lag,original,cams,axis,images,new_r,checks)
        if match<=0 or recent>=h:
            continue
        was,_,_=check_appearance(t,a,b,h,k,original,lag,cams,axis,images,old_r,checks)
        # Use raw angular resolution, similarity to the target viewing direction,
        # sensor sampling offset, age and the strongest fresh appearance check.
        direction=grid[p]/np.linalg.norm(grid[p])
        view=(x-cams[h,k//P,:3,3])/new_r
        align=max(0.,min(1.,np.dot(view,direction)))
        quality=match*align*min(1.,z[i]/new_r)/(1+offsets[i]+h*.004)
        old_quality=was*min(1.,old_z[p]/old_r)/(1+a*.004)
        tol=.08+2*(sigma[i]+.015*old_z[p])
        support[i,0]=match;support[i,1]=now;support[i,2]=was;support[i,3]=old_quality
        # The same-time incumbent wins a tie on the same surface. Nearer claims
        # require recent static corroboration before they may occlude it.
        mode[i]=admissible(old_z[p],z[i],tol,bad[p],block,a==0,now>.80,quality,old_quality)
        if mode[i]>0:
            score[i]=quality
    return score,mode,support


@njit(cache=True)
def winners(pix,order,depth,sigma,quality,age,key):
    keep=np.zeros(len(pix),np.bool_)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and pix[order[j]]==pix[order[i]]:
            j+=1
        ids=order[i:j]
        k=choose(depth[ids],sigma[ids],quality[ids],age[ids],key[ids])
        if k>=0:
            keep[ids[k]]=True
        i=j
    return keep
