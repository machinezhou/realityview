"""Causal, independent facade reconstruction from white geometry and calibrated fisheyes.

No renderer checkpoints, learned features, target data or reference depth. Coordinates
are forward/left/up in the instantaneous ego frame, distances in metres.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F


LAGS = (4, 10, 18, 28)
STEP = 4
TILE = 2.5
SAMPLES = 121
ORIGIN = (-8., 0., 6.)
FOV = 110.
H, W = 720, 1280
FLIP = np.diag([1., -1., 1.])


def rays(device):
    y, x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    f = 640 / math.tan(math.radians(FOV / 2))
    a = math.radians(21)
    down = (y + .5 - 360) / f
    return torch.stack([math.cos(a) - down * math.sin(a), (640 - x - .5) / f,
                        -math.sin(a) - down * math.cos(a)], -1)


def cameras(rig, pose, current, device):
    # The calibration uses CARLA right, whereas the stored ego poses use left.
    rel = np.linalg.solve(current, pose)
    centers, axes = [], []
    for _, x, right, z, yaw in rig:
        a = math.radians(yaw)
        c, s = math.cos(a), math.sin(a)
        centers.append(rel[:3, :3] @ [x, -right, z] + rel[:3, 3])
        axes.append(np.array([[c, -s, 0], [-s, -c, 0], [0, 0, 1.]]) @ rel[:3, :3].T)
    return tuple(torch.as_tensor(np.array(v), device=device, dtype=torch.float32) for v in (centers, axes))


def fisheye(local):
    """Camera right and down normalized to a radius of 1 at 90 degrees."""
    front, right, up = local.unbind(-1)
    r = torch.hypot(right, up).clamp_min(1e-7)
    k = torch.atan2(r, front) * (2 / math.pi) / r
    return torch.stack([right * k, -up * k], -1)


def project(xyz, centers, axes):
    local = torch.bmm(xyz[None] - centers[:, None], axes.transpose(1, 2))
    return fisheye(local), local


def sample(rgb, uv):
    return F.grid_sample(rgb, uv, align_corners=False, padding_mode='border')


def packed_sample(images, cam, uv):
    # All queries of one point share a source camera. Pack along the y dimension.
    v, c, h, w = images.shape
    strip = images.permute(1, 0, 2, 3).reshape(1, c, v * h, w)
    grid = torch.stack([uv[..., 0], (uv[..., 1] + 1 + 2 * cam[:, None]) / v - 1], -1)
    return sample(strip, grid[None])[0].permute(1, 2, 0)


@dataclass
class Frame:
    t: int
    pose: np.ndarray
    image: torch.Tensor
    # White target geometry splatted into each camera, used only as soft occlusion evidence.
    cover: torch.Tensor
    owner: torch.Tensor


def bins(uv):
    xy = ((uv + 1) * 160).long().clamp(0, 319)
    return xy[..., 0] + 320 * xy[..., 1]


def snapshot(t, pose, fish, z, instance, ray, rig):
    centers, axes = cameras(rig, pose, pose, z.device)
    sub = (slice(1, None, 2), slice(1, None, 2))
    xyz = ray[sub].reshape(-1, 3) * z[sub].reshape(-1, 1) + z.new_tensor(ORIGIN)
    uv, local = project(xyz, centers, axes)
    inside = (local[..., 0] > 0) & (z[sub].flatten() > 0)
    dst = bins(uv)
    dist = torch.linalg.vector_norm(local, dim=-1).masked_fill(~inside, torch.inf)
    cover = z.new_full((4, 320 * 320), torch.inf)
    cover.scatter_reduce_(1, dst, dist, 'amin')
    match = inside & (dist == cover.gather(1, dst))
    owner = torch.full_like(cover, -1, dtype=torch.long)
    owner.scatter_reduce_(1, dst, torch.where(match, instance[sub].flatten(), -1), 'amax')
    return Frame(t, pose, fish, cover, owner)


@dataclass
class Facade:
    pixel: torch.Tensor
    depth: torch.Tensor
    ray: torch.Tensor
    normal: torch.Tensor
    face: torch.Tensor
    uv: torch.Tensor
    tile: torch.Tensor
    tile_id: torch.Tensor
    parent: torch.Tensor


def tile_number(face, uv):
    # Metric coordinates within each box face, with signed tile indices.
    a, b = torch.floor(uv / TILE).long().unbind(-1)
    return (face << 32) + ((a + 32768) << 16) + b + 32768


class Boxes:
    def __init__(self, layer, device):
        elements = [e for e in layer['elements'] if e['semantic'] == 3]
        assert all(e['form'] == 'box' for e in elements)
        n = max(e['instance'] for e in elements) + 1
        data = np.zeros((n, 15))
        for e in elements:
            # Fields from the white static layer only. Ignore simulator object keys.
            data[e['instance']] = np.r_[e['center'], e['half'], np.ravel(e['rotation'])]
        self.data = torch.as_tensor(data, device=device, dtype=torch.float32)

    def surfaces(self, s, ids, z, ray, pose):
        p = torch.where(((s == 3) & (z > 0) & (z < 80)).flatten())[0]
        if not len(p):
            return None
        k = ids.flatten()[p]
        dep = z.flatten()[p]
        r = ray.view(-1, 3)[p]
        one = self.data[k]
        origin = z.new_tensor(ORIGIN)
        rot = z.new_tensor(FLIP @ pose[:3, :3])
        world = (origin + r * dep[:, None]) @ rot.T + z.new_tensor(FLIP @ pose[:3, 3])
        axes = one[:, 6:].view(-1, 3, 3)
        local = torch.bmm((world - one[:, :3])[:, None], axes).squeeze(1)
        gap, side = (local.abs() - one[:, 3:6]).abs().min(1)
        a = torch.arange(len(k), device=z.device)
        sign = torch.sign(local[a, side])
        normal = (axes[a, :, side] * sign[:, None]) @ rot
        # Reject roofs, inside/back-facing surfaces and inconsistent box intersections.
        use = (normal[:, 2].abs() < .45) & ((normal * r).sum(1) < -.015) & (gap < .01)
        if not use.any():
            return None
        uv = torch.stack([local[a, (side+1) % 3], local[a, (side+2) % 3]], 1)[use]
        face = (6 * k + 2 * side + (sign > 0).long())[use]
        keys, tile = torch.unique(tile_number(face, uv), sorted=True, return_inverse=True)
        _, parent = torch.unique(keys >> 32, sorted=True, return_inverse=True)
        return Facade(p[use], dep[use], r[use], normal[use], face, uv, tile, keys, parent)


class Sources:
    def __init__(self, frames, rig):
        self.frames = frames
        current = frames[0]
        assert all(current.t - src.t == lag for lag, src in zip((0, *LAGS), frames, strict=False))
        self.centers, self.axes = (torch.cat(rows) for rows in zip(*[
            cameras(rig, src.pose, current.pose, current.image.device) for src in frames]))
        self.image = torch.cat([src.image for src in frames])
        self.cover = torch.cat([src.cover for src in frames])
        self.owner = torch.cat([src.owner for src in frames])

    def quality(self, xyz, normals, faces):
        uv, local = project(xyz, self.centers, self.axes)
        dist = torch.linalg.vector_norm(local, dim=-1).clamp_min(.01)
        radius = uv.square().sum(-1)
        dest = bins(uv)
        # The proxy may be wrong. A closer different object downweights this camera only.
        behind = (self.cover.gather(1, dest) + .4 < dist) & (self.owner.gather(1, dest) != faces // 6)
        facing = ((self.centers[:,None]*normals[None]).sum(-1) - (xyz * normals).sum(-1)) / dist
        valid = (radius < .985) & (local[..., 0] > 0)
        q = (1 - .78 * radius) * (.25 + .75 * facing.clamp(0, 1))
        q *= torch.where(behind, .14, 1.)
        return torch.where(valid, q, 0.), uv, dist

    def sweep(self, wall, site, factors):
        """Warp the same plane hypotheses to simultaneous and earlier cameras."""
        r = wall.ray[site] * wall.depth[site, None]
        origin = r.new_tensor(ORIGIN)
        q, _, _ = self.quality(origin + r, wall.normal[site], wall.face[site])
        primary, second = q[:4].topk(2, dim=0).indices
        prev = [q[j:j+4].argmax(0) + j for j in range(4, len(q), 4)]
        a = torch.arange(len(r), device=r.device)
        # Direct projections in the source lens. No rectification or repeated image warps.
        gray = torch.cat([item.image.mean(1, keepdim=True) for item in self.frames])
        for start,camera in zip((0, 0, *range(4,len(q),4)),(primary, second,*prev),strict=True):
            eye = self.centers[camera]
            rotation = self.axes[camera].transpose(1, 2)
            base = torch.bmm((origin - eye)[:, None], rotation)
            vec = torch.bmm(r[:, None], rotation)
            local = base + vec / (1 + factors[None, :, None])
            uv = fisheye(local)
            visible = (uv.square().sum(-1) < .975) & (local[..., 0] > 0)
            # Keep the normalized grid identical for a present-only control regardless
            # of how many historical frames are available.
            values = packed_sample(gray[start:start+4], camera-start, uv)[..., 0]
            yield (values, visible, q[camera, a], eye)

def steps(device):
    j = torch.linspace(-1, 1, SAMPLES, device=device)
    j[SAMPLES//2] = 0
    # k = Z_white / Z - 1. Scale is shared by points on a parallel plane.
    return j * (.32 + torch.where(j < 0, .46, 1.) * j.abs())


def totals(src, index, n):
    return src.new_zeros((n, *src.shape[1:])).index_add_(0, index, src)


def match(a, b, tile, n):
    """Contrast-normalized correlation within each physical surface tile."""
    x, va, qa, _ = a
    y, vb, qb, _ = b
    w = (qa * qb).sqrt()
    valid = (va & vb) * w[:, None]
    # Center first to keep covariance stable.
    x = x - 128
    y = y - 128
    count = totals(valid, tile, n)
    area = totals(w[:, None], tile, n)
    inv = count.clamp_min(.01).reciprocal()
    mx = totals(x * valid, tile, n) * inv
    my = totals(y * valid, tile, n) * inv
    vx = (totals(x.square() * valid, tile, n) * inv - mx.square()).clamp_min(0)
    vy = (totals(y.square() * valid, tile, n) * inv - my.square()).clamp_min(0)
    cov = totals(x*y*valid, tile, n) * inv - mx*my
    score = 2*cov / (vx + vy + 50)
    score = score * torch.exp(-((mx-my)/45).square()) - .12 * ((mx-my).abs()/40).clamp(max=1)
    # Never reward a hypothesis for removing difficult sites.
    weight = (area/10).clamp(max=1) * (area > 3)
    return torch.where(count >= .8*area, score, -.25) * weight, weight


def estimate(score, weight, parent, factors):
    """Shared face search with per-tile dissent and an explicit original-position option."""
    mid = len(factors)//2
    n = int(parent.max()) + 1
    local = score / weight.clamp_min(.01)
    reliable = weight.clamp(max=1) * (local.amax(1, keepdim=True) > .18)
    face = (totals(local.clamp_min(0)*reliable, parent, n) /
            totals(reliable, parent, n).clamp_min(1))[parent]
    combined = local + .3*face
    # Penalize large changes and leave the plane untouched unless evidence improves.
    merit = combined - .05*factors.abs()
    peak, index = merit.max(1)
    row = torch.arange(len(score), device=score.device)
    gain = local[row, index] - local[:, mid]
    sep = (factors[None] - factors[index, None]).abs() > .05
    margin = peak - merit.masked_fill(~sep, -torch.inf).amax(1)
    # Strong self-support, or corroboration from elsewhere on the same face.
    supported = (face[row, index] > .22) & (face[row, index] > face[:, mid]+.035)
    ok = ((local[row, index] > .25) & (gain > .055) & (weight[:, 0] >= .48)
          & ((margin > .025) | supported) & (index > 0) & (index < len(factors)-1))
    low, high = (index-1).clamp_min(0), (index+1).clamp_max(len(factors)-1)
    l, r = merit[row, low], merit[row, high]
    offset = (.5*(r-l)/(2*peak-l-r).clamp_min(1e-6)).clamp(-.5, .5)
    k = factors[index] + offset * (factors[high]-factors[low])*.5
    return torch.where(ok, k, 0.), torch.where(ok, local[row, index].clamp(0, 1), 0.)


def tile_corrections(sources, wall):
    x, y = wall.pixel % W, wall.pixel // W
    site = torch.where((x % STEP == STEP//2) & (y % STEP == STEP//2))[0]
    n = len(wall.tile_id)
    factors = steps(wall.pixel.device)
    if not len(site):
        zero = wall.depth.new_zeros(n)
        return (zero, zero), (zero, zero)
    # Sorted samples also reduce density-dependent variation in the sums.
    site = site[torch.argsort(wall.tile[site], stable=True)]
    tile = wall.tile[site]
    seq = sources.sweep(wall, site, factors)
    first = next(seq)
    score, weight = match(first, next(seq), tile, n)
    now = estimate(score, weight, wall.parent, factors)
    for pair in seq:
        vote, conf = match(first, pair, tile, n)
        score += vote
        weight += conf
    all_time = estimate(score, weight, wall.parent, factors)
    return now, all_time


def interpolate(wall, change, confidence):
    """Interpolate only nearby compatible planes, never across a face or a rejected tile."""
    k0 = change[wall.tile]
    q = wall.uv/TILE - .5
    frac = q - torch.floor(q)
    base = tile_number(wall.face, wall.uv - TILE/2)
    num = torch.zeros_like(k0)
    den = torch.zeros_like(k0)
    for a in (0, 1):
        for b in (0, 1):
            key = base + a*65536 + b
            i = torch.searchsorted(wall.tile_id, key).clamp_max(len(change)-1)
            ok = (wall.tile_id[i] == key) & ((change[i]-k0).abs() < .035)
            blend = (1-(a-frac[:, 0]).abs()) * (1-(b-frac[:, 1]).abs())
            w = ok * blend * confidence[i]
            num += w * change[i]
            den += w
    return torch.where((confidence[wall.tile] > 0) & (den > 0), num/den.clamp_min(1e-6), 0.)


def current(images, cam, ray, depths, centers, axes):
    origin = ray.new_tensor(ORIGIN)
    points = origin + ray[:, None] * depths[..., None]
    direction = torch.bmm(points - centers[cam, None], axes[cam].transpose(1, 2))
    uv = fisheye(direction)
    ok = (uv.square().sum(-1) < .985) & (direction[..., 0] > 0)
    rgb = packed_sample(images[:4], cam, uv)
    return rgb, ok


def kernel(image, cam, loc):
    """Redistribute the four original RGB samples by their phase about the projected point."""
    v = loc * 320 + 319.5
    left = v.floor()
    accum = torch.zeros((len(loc), 3), device=loc.device)
    total = torch.zeros_like(accum[:, :1])
    for dx in (0, 1):
        for dy in (0, 1):
            pt = left + loc.new_tensor([dx, dy])
            wt = torch.exp(-.5*((pt-v)/.40).square().sum(-1, keepdim=True))
            x, y = pt.long().clamp(0, 639).unbind(-1)
            accum += image[cam, :, y, x] * wt
            total += wt
    return accum/total.clamp_min(1e-8), total[:, 0]


def texture(sources, wall, a, xyz, current_rgb, active, cam):
    """Retrieve history by physical surface position, retaining individual subpixel coordinates.

    Reject inconsistent color from old views. Reconstruct at native resolution directly
    from raw observations; don't recursively average previously rendered images.
    """
    q, uv, dist = sources.quality(xyz, wall.normal[a], wall.face[a])
    row = torch.arange(len(xyz), device=q.device)
    views = []
    for start in range(4, len(q), 4):
        j = start + q[start:start+4].argmax(0)
        loc = uv[j, row]
        c = packed_sample(sources.image[start:start+4], j-start, loc[:, None])[:, 0]
        prior = q[j, row] * (25/dist[j, row].clamp(5, 65)).sqrt()
        # Favor cameras with useful image area; discard background leaking through a proxy.
        raw, phase = kernel(sources.image, j, loc)
        views.append((c, prior, raw, phase))
    if not views:
        return current_rgb, current_rgb, torch.zeros_like(active)
    colors, weights, raw, phase = (torch.stack(xs) for xs in zip(*views))
    cur = q[:4].amax(0).clamp_min(.12)
    # A robust support test on RGB. Sharp observations survive, unrelated texture cannot
    # become a blurred average merely because it occupies the same white surface.
    delta = (colors - current_rgb).abs().mean(-1)
    weights = weights * torch.exp(-(delta/22).square()) * (delta < 48) * active
    total = weights.sum(0)
    frac = (total / (total + cur*1.2)).clamp_max(.68)
    mean = (colors*weights[..., None]).sum(0) / total[:, None].clamp_min(1e-6)
    rebuilt = torch.lerp(current_rgb, mean, frac[:, None])
    # Use actual sensor phases only where more than one observation contributes.
    raw0, phase0 = kernel(sources.image, cam, uv[cam, row])
    w = weights * phase
    anchor = (cur * 1.2 * phase0).clamp_min(w.sum(0) * .47)
    detail = ((raw*w[..., None]).sum(0) + raw0*anchor[:, None]) / (w.sum(0)+anchor)[:, None]
    use = frac > .05
    return rebuilt, torch.where(use[:, None], detail, current_rgb), use


def reconstruct(wall, sources):
    """Return sparse, native-resolution RGBs with identical domains and current camera."""
    now, fused = tile_corrections(sources, wall)
    k = torch.stack([torch.zeros_like(wall.depth), interpolate(wall, *now),
                     interpolate(wall, *fused)], 1)
    out = []
    for a in torch.arange(len(wall.pixel), device=k.device).split(65536):
        ray = wall.ray[a]
        p = ray.new_tensor(ORIGIN) + ray * wall.depth[a, None]
        q = sources.quality(p, wall.normal[a], wall.face[a])[0][:4]
        quality, cam = q.max(0)
        proposed = wall.depth[a, None] / (1 + k[a])
        rgb, front = current(sources.image, cam, ray, proposed, sources.centers, sources.axes)
        good = front & (quality[:, None] > 0)
        final_z = torch.where(good, proposed, wall.depth[a, None])
        xyz = ray.new_tensor(ORIGIN) + ray * final_z[:, 2:3]
        pix = torch.where(good[..., None], rgb, rgb[:, :1])
        active = good[:, 0]
        rebuilt, detail, memory = texture(sources, wall, a, xyz, pix[:, 2], active, cam)
        pix = torch.cat([pix, rebuilt[:, None], detail[:, None]], 1)
        pix = pix.masked_fill(~active[:, None, None], 0)
        out.append((pix.round().clamp(0, 255).byte(), final_z, torch.where(active, cam, -1), memory))
    rgb, z, cam, history = (torch.cat(chunk) for chunk in zip(*out))
    assert torch.isfinite(z).all() and (z > 0).all()
    return dict(pixel=wall.pixel.int(), face=wall.face.int(), cam=cam.to(torch.int8),
                z=z, rgb=rgb, history=history)
