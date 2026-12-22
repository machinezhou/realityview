"""Fit a local surface to raw measurements before using any road prior."""
import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def refine(d, vec, heights):
    result = d.copy()
    state = np.zeros(d.shape, np.uint8)
    n, h, w = d.shape
    for i in prange(n*h):
        j, y = i // h, i % h
        if y < 6 or y >= h-6:
            continue
        H = heights[j]
        for x in range(6, w-6):
            r = d[j,y,x]
            vx, vy, vz = vec[j,y,x]
            if r <= .25 or vz >= -H/20 or abs(H + vz*r) >= .15*H:
                continue
            # Use the raw centre to identify a layer. Reject a step even if the
            # more densely sampled side would win a majority in the window.
            state[j,y,x] = 1
            z0 = H + vz*r
            sx = sy = sz = xx = xy = yy = xz = yz = zz = 0.
            count = 0
            crossed = False
            for a in range(-6,7,3):
                for b in range(-6,7,3):
                    q = d[j,y+a,x+b]
                    if q <= .25:
                        continue
                    u,v,wz = vec[j,y+a,x+b]
                    z = H + wz*q
                    dx = u*q - vx*r
                    dy = v*q - vy*r
                    if abs(z-z0) > .055 or dx*dx + dy*dy > (.15 + .16*r)**2:
                        if abs(a) <= 3 and abs(b) <= 3:
                            crossed = True
                        continue
                    count += 1
                    sx += dx
                    sy += dy
                    sz += z
                    xx += dx*dx
                    xy += dx*dy
                    yy += dy*dy
                    xz += dx*z
                    yz += dy*z
                    zz += z*z
            if count < 17 or crossed:
                continue
            mx, my, mz = sx/count, sy/count, sz/count
            xx -= sx*mx
            yy -= sy*my
            xy -= sx*my
            xz -= sx*mz
            yz -= sy*mz
            det = xx*yy-xy*xy
            if det <= 1e-11 or det < .0005*(xx+yy)**2:
                continue
            gx = (yy*xz-xy*yz)/det
            gy = (xx*yz-xy*xz)/det
            offset = mz - gx*mx - gy*my
            residual = max(0., (zz-sz*mz-gx*xz-gy*yz)/count)
            # Heights in metres. Never project a displaced plane or a ramp
            # down onto the rig datum. Abstention retains the native value.
            if residual > .016**2 or abs(offset-z0) > .028:
                continue
            state[j,y,x] = 2
            if abs(offset) > .035 or abs(z0) > .045 or gx*gx+gy*gy > .055**2:
                continue
            result[j,y,x] = -H/vz
            state[j,y,x] = 3
    return result, state
