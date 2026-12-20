"""Transfer visible observations, never synthetic cues, to gaps in the current frame."""
import sys

import numpy as np
import cv2
from numba import njit

from paired_common import OUT, N, save, meta, digest
from paired_project import archive
from realityview.render import eligible_holes

ARMS = ('allpast','static','withhold')


@njit(cache=True)
def scatter(src,valid,ids,dynamic,idx,view,k,t,buffer,owners,ages,prior):
    h,w = valid.shape
    for row in range(h):
        for col in range(w):
            if not valid[row,col]:
                continue
            z = src[row,col]
            x = (col-k[0,2])*z/k[0,0]
            y = (row-k[1,2])*z/k[1,1]
            d = view[2,0]*x+view[2,1]*y+view[2,2]*z+view[2,3]
            if d<=.1:
                continue
            u = k[0,0]*(view[0,0]*x+view[0,1]*y+view[0,2]*z+view[0,3])/d+k[0,2]
            v = k[1,1]*(view[1,0]*x+view[1,1]*y+view[1,2]*z+view[1,3])/d+k[1,2]
            if not (-1<u<w and -1<v<h):
                continue
            for b in range(max(0,int(np.floor(v))),min(h,int(np.ceil(v))+1)):
                for a in range(max(0,int(np.floor(u))),min(w,int(np.ceil(u))+1)):
                    if not prior[b,a]:
                        continue
                    for option in range(2):
                        if option==1 and dynamic[row,col]:
                            continue
                        gap = t-idx
                        if gap<ages[option,b,a] or (gap==ages[option,b,a] and d<buffer[option,b,a]):
                            ages[option,b,a] = gap
                            owners[option,b,a] = ids[row,col]
                            buffer[option,b,a] = d


def read(folder):
    with np.load(OUT/f'{folder}/masks.npz') as d:
        return [np.unpackbits(d[k]).reshape(d['shape']).astype(bool) for k in ['alpha','dynamic']]


def run():
    data = dict(np.load(OUT/'poses.npz'))
    cams = data['ego'] @ data['mid']
    k = data['mid_k']
    base = OUT/'mid_visual2'
    log = meta(base/'log.json')
    reference = meta(OUT/'volume_tangent/summary.json')
    current,ego = read('mid_visual2')
    alpha,move = read('mid_moving')
    assert np.array_equal(current,alpha)
    streams = {}
    for label in ARMS:
        path = OUT/('mid_'+label)
        (path/'frames_pc').mkdir(parents=True)
        (path/'history').mkdir()
        (path/'camera_pose.npz').symlink_to(base/'camera_pose.npz')
        streams[label] = dict(folder=path,alpha=[],dyn=[],rows=[])
    memory = {}
    for t in range(N):
        memory.pop(t-11,None)
        rgb_file = base/f'frames_pc/{t:04d}.png'
        assert digest(rgb_file)==log['frames'][t]['rgb']
        rgb = cv2.imread(str(rgb_file))
        area = eligible_holes(current[t],1024,9)
        assert not np.any(area&current[t])
        depths = np.full((2,480,832),np.inf,'f')
        indices = np.full((2,480,832),-1,np.int32)
        age = np.full((2,480,832),255,np.uint8)
        for j in range(t-1,max(-1,t-11),-1):
            z,ids,_ = memory[j]
            scatter(z,(ids>=0)&~ego[j],ids,move[j],j,np.linalg.inv(cams[t])@cams[j],k,t,
                    depths,indices,age,area)
        volume = OUT/f'volume_tangent/{t:03d}.npz'
        assert digest(volume)==reference['rows'][t]['sha256']
        with np.load(volume) as d:
            protected = d['idx']>=0
        for label,stream in streams.items():
            a = int(label!='allpast')
            used = age[a]<=10
            if label=='withhold':
                used &= ~protected
            assert np.all(used<=area)
            out = rgb.copy()
            for gap in np.unique(age[a][used]):
                keep = used&(age[a]==gap)
                out[keep] = memory[t-int(gap)][2][indices[a][keep]]
            assert np.array_equal(out[current[t]],rgb[current[t]])
            f = stream['folder']/f'frames_pc/{t:04d}.png'
            assert cv2.imwrite(str(f),out,[cv2.IMWRITE_PNG_COMPRESSION,2])
            path = stream['folder']/f'history/{t:03d}.npz'
            np.savez(path,flat=np.flatnonzero(used).astype('int32'),z=depths[a][used],idx=indices[a][used],
                     age=age[a][used])
            stream['alpha'].append(current[t]|used)
            stream['dyn'].append(move[t])
            stream['rows'].append(dict(t=t,rgb=digest(f),history=digest(path),added=int(used.sum()),
                                       supported=float((current[t]|used)[~ego[t]].mean())))
        raw = base/f'records/{t:03d}.npz'
        assert digest(raw)==log['frames'][t]['geometry']
        with np.load(raw) as d:
            memory[t] = d['z'],d['owner'],np.load(OUT/f'lenses/{t:03d}.npy').reshape(-1,3)
    for k,stream in streams.items():
        archive(**stream,mesh=log['mesh'])
        print(k,sum(row['added'] for row in stream['rows']))


if __name__=='__main__':
    run()
