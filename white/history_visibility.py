"""Opt-in M inference. Apply the RT4 correspondence to the actual E5 taps."""
import torch

from source_visibility import VisibleGenerator


def identities(ids, depth, actors):
    """Map frame-local vehicle indices to tracks. Keep map IDs in a separate namespace."""
    tracks = [a["track"] for a in actors]
    if len(tracks) >= 1024 or len(set(tracks)) != len(tracks):
        raise ValueError("Ambiguous track table")
    # Road 0 is valid. Empty cells must never be read as road.
    index = torch.as_tensor([0, *range(1, len(tracks)+1)], device=ids.device)
    if tracks:
        index[1:] = -1-torch.as_tensor(tracks, device=ids.device, dtype=torch.long)
    static = torch.where(ids >= 1024, ids.long(), -2**62)
    keys = torch.where(ids < len(index), index[ids.long().clamp(0, len(index)-1)], static)
    return torch.where(depth > 0, keys, -2**62)


class HistoryGenerator(VisibleGenerator):
    """Caller supplies consecutive SR records. A reset also discards the ID map."""
    def __init__(self, rig, width=48):
        super().__init__(rig,width)
        self.reset()

    def reset(self):
        self.previous = None
        self.last_time = None
        self.mixed = []

    def warp_history(self, history, offset, valid):
        i = self._cursor
        self._cursor += 1
        current = self._keys[i]
        previous = self._keys[i-1] if i else self.previous
        shift = offset[:,:,4::8,4::8]
        grid = (self.history_xy+shift).permute(0,2,3,1)
        height,width = history.shape[-2:]
        # Use the same normalized grid as Temporal.warp_history. The shader already
        # verified depth and track at the continuous location, but not these taps.
        pos = (grid+1)*grid.new_tensor([width/2,height/2])-.5
        x,y = pos.unbind(-1)
        sampled = torch.zeros_like(history, dtype=torch.float32)
        rejected = torch.zeros_like(x)
        for v in (y.floor(), y.floor()+1):
            for u in (x.floor(), x.floor()+1):
                inside = (u>=0)&(u<width)&(v>=0)&(v<height)
                row,col = v.long().clamp(0,height-1),u.long().clamp(0,width-1)
                same = (previous[row,col]==current)&(current != -2**62)
                weight = inside*(1-(u-x).abs())*(1-(v-y).abs())
                rejected += weight*(~same)
                values = history.flatten(2).gather(2,(row*width+col).flatten(1)[:,None].expand(
                    -1,history.shape[1],-1)).view_as(history)
                sampled += values*(weight*same)[:,None]
        # Preserve the exact frozen path wherever no incompatible tap contributes.
        stationary = (shift==0).all(1)
        rejected = torch.where(stationary, (previous!=current).float(), rejected)
        ok = valid[:,4::8,4::8]
        self.mixed.append(rejected*ok)
        ref = super().warp_history(history,offset,valid)
        corrected = torch.where(stationary[:,None], torch.zeros_like(sampled), sampled)
        return torch.where((rejected>0)[:,None]&ok[:,None],corrected.to(ref.dtype),ref)

    def forward(self, inputs, history=None, *, source, snapshots):
        if history is None:
            self.reset()
        if len(snapshots)!=len(inputs[1]) or (history is not None and self.previous is None):
            raise ValueError("Unpaired history or snapshots")
        times = [s["ns"] for s in snapshots]
        stamps = ([self.last_time] if history is not None else [])+times
        if any(abs(b-a-100_000_000)>1000 for a,b in zip(stamps,stamps[1:])):
            raise ValueError("Discontinuous CARLA exposure. Reset history first.")
        self._keys = [identities(k[4::8,4::8],z[4::8,4::8],s["actors"])
                      for k,z,s in zip(inputs[4],inputs[1],snapshots,strict=True)]
        self._cursor = int(history is None)
        self.mixed = [torch.zeros_like(self._keys[0][None],dtype=torch.float32)] if history is None else []
        try:
            result = super().forward(inputs,history,source=source)
            self.previous,self.last_time = self._keys[-1],times[-1]
            return result
        finally:
            del self._keys
