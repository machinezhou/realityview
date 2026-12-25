"""Isolated, causal seven-slot selector. Does not load data, labels or checkpoints."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from depth_choice import LAG, STEPS, colors, project, take


OFFSETS = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))
SLOTS = len(STEPS)
REJECT = -1


@dataclass
class Observations:
    # One row per target site. No reference information in these fields.
    rgb: torch.Tensor          # N x 7 x 2 times x 5 samples x 3 channels
    geometry: torch.Tensor     # N x 7 x 8
    valid: torch.Tensor        # N x 7
    past_valid: torch.Tensor   # N x 7
    camera: torch.Tensor       # N, arbitrary where no slot is valid
    uv: torch.Tensor           # N x 7 x 2, in the fixed camera


@torch.no_grad()
def observe(fish, ego, depth, eligible, history, rays, origin, rig):
    """Use only t and the oldest of the previous three records of this clip."""
    steps = depth.new_tensor(STEPS)[:, None, None]
    inv = 1/depth.clamp_min(.01) + steps/600
    points = origin + rays[:, None]/inv.clamp_min(1e-6)
    uv, valid = project(points, rig)
    valid &= (inv > 0) & eligible
    radius = uv.square().sum(-1)
    camera = radius[:, 0].masked_fill(~valid[:, 0], torch.inf).argmin(0)
    usable = take(valid, camera) & valid[:, 0].any(0)
    xy = take(uv.movedim(-1, 2), camera).movedim(1, -1)

    def patch(frame, grid, mask):
        values = [colors(frame, grid+depth.new_tensor(off)/320, camera) for off in OFFSETS]
        return torch.stack(values, 1).masked_fill(~mask[:, None, None], 0)

    now = patch(fish, uv, usable)
    past_ok = torch.zeros_like(usable)
    past = torch.zeros_like(now)
    if len(history) == LAG:
        image, pose = history[0]
        tr = depth.new_tensor(np.linalg.solve(pose, ego))
        old = torch.einsum('ij,jkhw->ikhw', tr[:3, :3], points) + tr[:3, 3, None, None, None]
        prev, front = project(old, rig)
        past_ok = usable & take(front & (radius < .98) & (prev.square().sum(-1) < .98), camera)
        past = patch(image, prev, past_ok)

    # Signed and absolute inverse-depth offset, axial depth, projection direction,
    # displacement from the anchor in the source image and a missing-history bit.
    g = torch.cat([steps.expand_as(inv)[..., None]/3, steps.abs().expand_as(inv)[..., None]/3,
                   depth.log1p().expand_as(inv)[..., None]/4, xy,
                   ((xy-xy[:1])*20).clamp(-4, 4), past_ok[..., None].float()], -1)
    g = g.masked_fill(~usable[..., None], 0)
    rgb = torch.stack((now, past), 1).permute(4, 5, 0, 1, 2, 3)
    return Observations(rgb.reshape(-1, SLOTS, 2, 5, 3).half(),
                        g.permute(1, 2, 0, 3).reshape(-1, SLOTS, 8),
                        usable.flatten(1).T, past_ok.flatten(1).T, camera.flatten(),
                        xy.permute(1, 2, 0, 3).reshape(-1, SLOTS, 2))


class Selector(nn.Module):
    """Shared score for each actual position, conditioned on its own anchor."""
    def __init__(self):
        super().__init__()
        # RGB, signed spatial differences, absolute temporal differences.
        local = 2*5*3 + 2*4*3 + 5*3
        self.mlp = nn.Sequential(nn.Linear(2*local+8, 32), nn.SiLU(),
                                 nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, rgb, geometry):
        rgb = rgb.float()
        now, past = rgb.unbind(2)
        has_past = geometry[..., 7:8]
        color = torch.cat([now.flatten(2)/127.5-1, (past.flatten(2)/127.5-1)*has_past], -1)
        spatial = (rgb[..., 1:, :]-rgb[..., :1, :]).flatten(2)/32
        temporal = (now-past).abs().flatten(2)*has_past/32
        local = torch.cat((color, spatial, temporal), -1)
        x = torch.cat((local, local[:, :1].expand_as(local), geometry), -1)
        return self.mlp(x).squeeze(-1)


def decide(logits, valid):
    """Keep a passing anchor even if a different candidate has a higher score."""
    scores = logits.masked_fill(~valid, -torch.inf)
    top, best = scores.max(1)
    chosen = torch.where(scores[:, 0] >= 0, 0, best)
    return torch.where((top >= 0) & valid[:, 0], chosen, REJECT)


def permutation(obs, rng):
    """Shuffle entire local observations within a frame without changing slot ids.

    Use the same permutation for every slot so each slot keeps its own anchor.
    Group by camera and the full set of current and past validity bits.
    """
    bits = torch.cat((obs.valid, obs.past_valid), 1).long()
    weights = 1 << torch.arange(2*SLOTS, device=bits.device)
    group = ((obs.camera << (2*SLOTS)) + (bits*weights).sum(1)).cpu().numpy()
    order = rng.permutation(len(group))
    source = np.empty_like(order)
    source[np.argsort(group, kind='stable')] = order[np.argsort(group[order], kind='stable')]
    assert np.array_equal(group, group[source])
    return torch.as_tensor(source, device=bits.device)


@torch.no_grad()
def predict(model, obs, order=None):
    rgb = obs.rgb if order is None else obs.rgb[order]
    scores = torch.cat([model(p, g) for p, g in zip(rgb.split(8192), obs.geometry.split(8192))])
    if not torch.isfinite(scores).all():
        raise FloatingPointError('Non-finite scores')
    return decide(scores, obs.valid), scores
