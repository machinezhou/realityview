"""Compare two sealed original RGB sequences at the recorded acquisition times."""
import argparse
from pathlib import Path
import subprocess
import json

import cv2
import numpy as np

from diagnostics.real24_camera import local,read,save,sha


def pts_filter(times):
    ticks=[round((t-times[0])/1000) for t in times]
    if not ticks or min(np.diff(ticks),default=1)<=0:
        raise ValueError('Non-increasing exposure times')
    def tree(terms):
        if len(terms)<=8:
            return '+'.join(terms)
        h=len(terms)//2
        return f'({tree(terms[:h])})+({tree(terms[h:])})'
    # A balanced expression avoids the FFmpeg parser depth limit.
    expression=tree([f'eq(N,{i})*{t}' for i,t in enumerate(ticks)])
    return ticks,f"settb=1/1000000,setpts='{expression}'"


def write_video(path,sources,times):
    ticks,vf=pts_filter(times)
    if any(x.shape!=(len(times),720,1280,3) or x.dtype!=np.uint8 for x in sources):
        raise ValueError('Inconsistent raw sequence')
    fps=1e6/np.median(np.diff(ticks))
    args=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
          '-s',f'{1280*len(sources)}x720','-r',str(fps),'-i','-','-vf',vf,'-fps_mode','vfr',
          '-enc_time_base','1:1000000','-video_track_timescale','1000000','-c:v','libx264rgb',
          '-crf','0','-threads','3','-preset','veryfast','-movflags','faststart',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as video:
        for row in zip(*sources):
            video.stdin.write(np.hstack(row).tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError('Encoding failure')
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
            'frame=pts:stream=time_base','-of','json',str(path)]))
    if (data['streams'][0]['time_base']!='1/1000000' or
        [int(x['pts']) for x in data['frames']]!=ticks):
        raise ValueError('Time base or dropped frames')
    with subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',str(path),'-fps_mode','passthrough',
                           '-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE) as dec:
        for row in zip(*sources):
            frame=np.hstack(row)
            if dec.stdout.read(frame.nbytes)!=frame.tobytes():
                raise ValueError('RGB mismatch')
        if dec.stdout.read(1) or dec.wait():
            raise RuntimeError('Unexpected frames')
    return sha(path)


def review(root,runs,check,out):
    cv2.setNumThreads(1)
    cfg=read(root/'sealed.json')
    meta=[read(run/'config.json') for run in runs]
    for k in ('input_sha','reset','rig','precision','seed','torch','cuda','source'):
        if meta[0][k]!=meta[1][k]:
            raise ValueError(k)
    assert meta[0]['input_sha']==sha(root/'sealed.json')
    assert meta[0]['reset']==cfg['reset'] and meta[0]['rig']==cfg['rig']
    assert all(x['updates']==0 for x in meta)
    evidence=read(check/'check.json')
    assert evidence['input_sha']==meta[0]['input_sha']
    assert evidence['support_sha']==sha(check/'support.npy')
    assert evidence['models']==[m['checkpoint'] for m in meta]
    seq=[]
    effects=[]
    for run in runs:
        m=read(run/'result.json')
        assert m['full_sha']==sha(run/'full.npy') and m['video_sha']==sha(run/'raw.mp4')
        assert m['frames']==len(cfg['times'])
        seq.append(np.load(run/'full.npy',mmap_mode='r'))
        effects.append({k:float(np.mean(v)) for k,v in m['delta'].items()})
    clips={'comparison':seq}
    if not np.all(np.diff(cfg['times'])==100000000):
        clips.update({name:[v] for name,v in zip(('m23','m24'),seq)})
    hashes={name:write_video(out/(name+'.mp4'),s,cfg['times']) for name,s in clips.items()}
    rows=[]
    y,x=np.mgrid[:720,:1280].astype('f4')
    for t,reset in enumerate(cfg['reset']):
        if reset:
            continue
        file=f'{t:03}.npz'
        assert sha(root/file)==cfg['files'][file]
        with np.load(root/file) as f:
            motion=f['backward'].astype('f4')
            valid=(f['attributes'][:,:,3]&2)>0
            road=valid&(f['semantic']==1)
        coords=np.stack([x,y],-1)+motion
        metrics=[]
        for v in seq:
            prev=cv2.remap(v[t-1],coords,None,cv2.INTER_LINEAR)
            delta=np.abs(prev.astype('f4')-v[t]).mean(-1)
            metrics.append(dict(warped=float(delta[valid].mean()),road=float(delta[road].mean()),
                                raw=float(np.abs(v[t].astype('f4')-v[t-1]).mean())))
        rows.append(dict(t=t,values=metrics))
    save(out/'evidence.json',dict(script=sha(Path(__file__)),input_sha=meta[0]['input_sha'],
         models=evidence['models'],videos=hashes,temporal=rows,changes=effects,check=sha(check/'check.json'),
         note='Neither raw nor warped change is an accuracy measure. No third-person truth.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('input','first','second','check','out'):
        parser.add_argument(key)
    args=parser.parse_args()
    review(local(args.input),[local(args.first),local(args.second)],local(args.check),local(args.out))
