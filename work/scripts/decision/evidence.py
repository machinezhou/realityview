"""Shared causal comparisons on a fixed set of physical viewpoints."""
import math
import numpy as np
from numba import njit
from night_policy import sample, diff

PIX = 768*768


def viewpoints(cams, ages, spacing=.40):
    """Rotating a stationary lens or repeatedly reading it adds no distance evidence."""
    keep = []
    for h in ages:
        if h >= len(cams):
            continue
        if all(np.linalg.norm(cams[h,0,:3,3]-cams[k,0,:3,3]) >= spacing for k in keep):
            keep.append(h)
    return np.asarray(keep, dtype=np.int32)


@njit(cache=True)
def observation(t, h, point, direction, color, cams, dist, raw):
    """At most one vote per epoch. A foreground occluder casts no negative vote."""
    best = angle = 0.
    clear = False
    for j in range(4):
        cam = cams[h,j]
        p, r = sample(cam, point[0], point[1], point[2], False)
        if p < 0 or r <= .25 or r > 120:
            continue
        k = j*PIX + p
        a = dist[t-h,k]
        if a <= .25:
            continue
        tol = .075 + .032*r
        if a > r + 3*tol:
            if min(dist[t-h,k-1], dist[t-h,k+1], dist[t-h,k-768], dist[t-h,k+768]) > r + 1.5*tol:
                clear = True
            continue
        e = abs(a-r)/tol
        if e > 2.:
            continue
        dc = diff(color, raw[t-h,k])/3.
        if dc > 24:
            continue
        cs = ((point[0]-cam[0,3])*direction[0] + (point[1]-cam[1,3])*direction[1] +
              (point[2]-cam[2,3])*direction[2])/r
        sn = math.sqrt(max(0., 1.-cs*cs))
        score = min(sn/.14, 1.) / ((1.+e*e)*(1.+.003*dc*dc))
        if score > best:
            best, angle = score, sn
    # Inconsistent simultaneous cameras cannot certify an empty ray.
    return best, angle, clear and best == 0.


@njit(cache=True)
def compare(t, ages, eye, direction, a, b, ca, cb, cams, dist, raw, old_age=0, new_age=0):
    """One common pool. Reject reuse of either source epoch and adjacent exposures."""
    p = eye + direction*a
    q = eye + direction*b
    sa = sb = 0.
    na = nb = bad_a = bad_b = 0
    first = 100
    last = -1
    for h in ages:
        if abs(h-old_age) < 2 or abs(h-new_age) < 2:
            continue
        x, ax, free_a = observation(t,h,p,direction,ca,cams,dist,raw)
        y, ay, free_b = observation(t,h,q,direction,cb,cams,dist,raw)
        # Reject sub-pixel baselines for positive votes. A measured empty
        # corridor is separately recorded, never inferred from missing depth.
        if x >= .10 and ax >= .022:
            na += 1
            sa += x
        if y >= .10 and ay >= .022:
            nb += 1
            sb += y
            first = min(first,h)
            last = max(last,h)
        if free_a:
            bad_a += 1
        if free_b:
            bad_b += 1
    return sa, sb, na, nb, bad_a, bad_b, last-first


@njit(cache=True)
def supported(sa, sb, na, nb, bad_a, bad_b, span):
    return (nb >= 2 and span >= 3 and sb > 1.25*sa + .40 and
            nb >= na and bad_b == 0 and sb >= .70)
