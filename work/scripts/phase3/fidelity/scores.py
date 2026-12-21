"""Paired color, structure and time diagnostics. All inputs are immutable outputs or GT."""
from collections import Counter
from pathlib import Path
import cv2 as cv
import numpy as np
from paired_common import CV_TO_UE, meta

SPEC = meta(Path(__file__).with_name('protocol.json'))


def gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def distance(a, b):
    return cv.absdiff(a, b).sum(axis=2, dtype=np.int16)


def regions(truth, rec, labels, t):
    rgb, z, obj, cat, ego = truth
    owner, age, depth = rec
    valid = owner >= 0
    lo, hi = SPEC['z_limit_m']
    fixed, scale = SPEC['z_tolerance']
    zone = (z > lo) & (z <= hi) & ~ego
    traffic = zone & ((cat == 14) | (cat == 15))
    actual = labels[t-age.astype(int), owner]
    match = zone & valid & (cat == actual) & (abs(z-depth) <= np.maximum(fixed, scale*z))
    covered = zone & valid
    parts = dict(match=match, mismatch=covered & ~match & (depth > 0),
                 direction=covered & (depth == 0), hole=zone & ~valid)
    assert np.array_equal(sum(m.astype('B') for m in parts.values()), zone)
    parts.update(frame=np.ones_like(valid), no_ego=~ego, ego=ego, zone=zone,
                 covered=covered, outside=~zone & ~ego, unsupported=~valid & ~ego,
                 supported=valid & ~ego, traffic=traffic, traffic_seen=traffic & valid,
                 traffic_hole=traffic & ~valid, traffic_match=traffic & match,
                 road_match=match & (cat == 1), green_match=match & np.isin(cat, [9, 23]),
                 structure_match=match & np.isin(cat, [3, 5, 6, 7, 8, 11]),
                 road_behind_car=traffic & valid & (actual == 1) & (depth-z > .15+.01*z),
                 static=zone & ~traffic, history_match=match & (age > 0))
    return parts


def color_fields(pc, gen, gt, replay):
    before, after = distance(pc, gt), distance(gen, gt)
    diff = before-after
    change = SPEC['change_over']*3
    fields = dict(before=before, after=after, edited=distance(pc, gen),
                  replay=distance(replay, gt), codec=distance(pc, replay),
                  gain=diff > change, loss=diff < -change,
                  saved=np.maximum(diff, 0), added=np.maximum(-diff, 0))
    for v in SPEC['rgb_tolerances']:
        a, b = before <= 3*v, after <= 3*v
        fields[f'pre{v}'], fields[f'post{v}'], fields[f'kept{v}'] = a, b, a & b
    return fields


def color(fields, region):
    ids = np.flatnonzero(region)
    return dict(n=len(ids), **{k: int(x.ravel()[ids].sum()) for k, x in fields.items()})


def erode(mask):
    r = SPEC['support_erosion_px']
    return cv.erode(mask.astype('B'), np.ones((2*r+1, 2*r+1), 'B')) > 0


def edges(im):
    return cv.Canny(cv.GaussianBlur(gray(im), (3, 3), 0), *SPEC['canny'], L2gradient=True) > 0


def near(e):
    r = SPEC['edge_radius_px']
    return cv.dilate(e.astype('B'), np.ones((2*r+1, 2*r+1), 'B')) > 0


def structure(pc, gen, gt, masks):
    a, b, ref = map(edges, (pc, gen, gt))
    ga, gb, gr = map(near, (a, b, ref))
    result = {}
    for name, scope in [('zone', masks['zone']), ('interior', erode(masks['covered'])),
                        ('matched_interior', erode(masks['covered']) & masks['match']),
                        ('hole_core', erode(masks['hole']))]:
        denom = ref & scope
        result[name] = dict(n=int(scope.sum()), ref=int(denom.sum()),
                            a=int((a & scope).sum()), b=int((b & scope).sum()),
                            a_near=int((scope & a & gr).sum()), b_near=int((scope & b & gr).sum()),
                            ref_a=int((denom & ga).sum()), ref_b=int((denom & gb).sum()))
    for name in ['traffic', 'ego'] + [k for k in masks if k.startswith('car_')]:
        m = masks[name]
        boundary = m & ~cv.erode(m.astype('B'), np.ones((3, 3), 'B')).astype(bool)
        boundary[:2] = boundary[-2:] = False
        boundary[:, :2] = boundary[:, -2:] = False
        result[name] = dict(n=int(boundary.sum()), a=int((ga & boundary).sum()),
                            b=int((gb & boundary).sum()), gt=int((gr & boundary).sum()))
    return result


def actor_links(route, a, b, intr, rays, previous, truth):
    # Reproject visible target samples on a rigid actor through its recorded motion.
    _, z, obj, cat, _ = previous
    _, z2, obj2, cat2, _ = truth
    key = 'rgb' if route == 'straight' else 'mid'
    c0 = np.asarray(a['cameras'][key]) @ CV_TO_UE
    c1 = np.asarray(b['cameras'][key]) @ CV_TO_UE
    for name, (oid, slot) in SPEC[route]['actors'].items():
        ids = np.flatnonzero((obj == oid) & ((cat == 14) | (cat == 15)) & (z > .25) & (z <= 120))
        m = np.linalg.inv(c1) @ b['actors'][slot] @ np.linalg.inv(a['actors'][slot]) @ c0
        xyz = rays[ids]*z.ravel()[ids, None]
        proj = (xyz @ m[:3, :3].T + m[:3, 3]) @ intr.T
        u, v = np.rint(proj[:, :2]/np.maximum(.1, proj[:, 2:])).astype('i').T
        ok = (proj[:, 2] > .25) & (u >= 0) & (v >= 0) & (u < z.shape[1]) & (v < z.shape[0])
        src, dst = ids[ok], v[ok]*z.shape[1]+u[ok]
        visible = (obj2.flat[dst] == oid) & (cat2.flat[dst] == cat.flat[src])
        visible &= abs(z2.flat[dst]-proj[ok, 2]) < .2+.01*z.flat[src]
        yield name, src[visible], dst[visible]


def time_scores(prev, curr, src, dst, scope):
    # Signed brightness residual against GT, then its absolute change on the same point.
    i, j = src[scope], dst[scope]
    return dict(n=len(i), **{k: int(np.abs(curr[k].ravel()[j]-prev[k].ravel()[i]).sum())
                             for k in ('before', 'after', 'gt', 'pc', 'gen')})


def time_state(pc, gen, gt, masks, valid):
    a, b, g = [gray(im).astype(np.int16) for im in (pc, gen, gt)]
    return dict(before=a-g, after=b-g, pc=a, gen=b, gt=g, valid=valid, match=masks['match'])


def time_group(prev, curr, links, actors):
    i, j = links
    common = prev['valid'].flat[i] & curr['valid'].flat[j]
    match = prev['match'].flat[i] & curr['match'].flat[j]
    switch = prev['valid'].flat[i] != curr['valid'].flat[j]
    result = {k: time_scores(prev, curr, i, j, m) for k, m in
              [('static', slice(None)), ('both', common), ('match', match), ('switch', switch)]}
    moving, seen = Counter(), Counter()
    for name, i, j in actors:
        common = prev['valid'].flat[i] & curr['valid'].flat[j]
        result[name] = time_scores(prev, curr, i, j, slice(None))
        moving.update(result[name])
        seen.update(time_scores(prev, curr, i, j, common))
    result.update(moving=dict(moving), moving_seen=dict(seen))
    return result
