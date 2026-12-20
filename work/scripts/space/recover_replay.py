"""Reproduce the delivered pictures with no reference imagery, annotations or review folder."""
from pathlib import Path
from common import N,np,camera,frame,digest,verify,file_at,save,Video
from environment import previous,STUDY
from env_body import OLD
from env_shift_project import PRIOR,ADD
from roadview import restore
from recover_consensus import RESULT
from recover_samples import HORIZON,isolated

REPLAY = STUDY/'recovery_replay8'


def run():
    isolated()
    camera()
    sources = (*OLD,PRIOR,ADD,RESULT)
    for path in sources:
        verify(path)
    REPLAY.mkdir()
    before,after = [Video(REPLAY/(name+'.mp4'),832,480) for name in ('before','after')]
    count = 0
    for t in range(N):
        valid,base,idx,src,w,_ = previous(t,8)
        im = frame(t).reshape(-1,3)[base]
        im[base<0] = 0
        im.reshape(-1,3)[idx] = restore(frame(t),src,w)
        for folder in sources:
            if folder==RESULT:
                before.write(im)
            with np.load(file_at(folder,t)) as a:
                f,key,age = a['flat'],a['owner'],a['age']
            assert not valid.flat[f].any() and np.all(age<=min(t,HORIZON))
            assert len(f)==len(np.unique(f)) and np.all((key>=0)&(key<4*768**2))
            for dt in np.unique(age):
                pick = age==dt
                im.reshape(-1,3)[f[pick]] = frame(t-int(dt)).reshape(-1,3)[key[pick]]
            valid.flat[f] = True
            if folder==RESULT:
                count += len(f)
        assert not im[~valid].any()
        after.write(im)
    result = dict(before=before.finish(),after=after.finish(),added=count,
                  code=digest(Path(__file__)),sources={p.name:digest(p/'frozen.json') for p in sources})
    save(REPLAY/'audit.json',result)
    print('Independent reproduction',count,result['after'])


if __name__=='__main__':
    run()
