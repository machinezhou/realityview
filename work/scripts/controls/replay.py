"""Frozen 8 m estimator-independent replay. Lossless NPZ only. Do not run two unused shadow diagnostics."""
from common import *
import inspect,os,zipfile
import night_legacy as legacy, night_scene as scene, night_policy as policy, night_clean as clean, night_front as front
from pathlib import Path

def compressed(path,**values):
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as f:
        for k,value in values.items():
            with f.open(k+'.npy','w',force_zip64=True) as a:
                np.lib.format.write_array(a,np.asanyarray(value),allow_pickle=False)


def only_lateral():
    # front/extent previously supplied subset assertions only. Neither produces
    # an input value for lateral. Recheck the output against the original on A.
    original=inspect.getsource(front.run)
    start=original.index('    if compact:')
    end=original.index('    meta = verify(path)',start)
    src=original[:start]+'    assert compact==2\n'+original[end:]
    src=src[:src.index('        if compact:')]+src[src.index('        keep = ~np.isin(f,lost)'):]
    exec(compile(src,'lateral_only','exec'),front.__dict__)
    os.environ['NIGHT_COMPACT']='2'
    front.run()


if __name__=='__main__':
    isolate()
    assert not (ROOT/'runs/phase4_1').exists()
    np.savez=compressed
    legacy.main()
    for func in (scene.run,policy.run,clean.run,only_lateral):
        print('starting',func.__module__,func.__name__,flush=True)
        func()
    verify(BASE/'lateral')
    print('PASS replay',BASE.name)
