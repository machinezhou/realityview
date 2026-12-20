"""Replay the existing 8 m layers with new ranges and poses in an isolated tree."""
import sys
from common import BASE,cv,np,N,verify,save,camera,file_at,isolate,digest,meta
import roadview,road_sight,road_rays,environment
import env_visibility,env_history,env_fusion,env_motion,env_recheck,env_texture,env_columns
import env_body,env_shift,env_shift_project
import recover_samples,recover_sight,recover_faces,recover_center,recover_finish,recover_consensus


def prepare():
    isolate()
    assert not (BASE/'oracle').exists()
    rig = camera()
    if (BASE/'study/native5/frozen.json').exists():
        return projection(rig)
    meta_ref = verify(BASE/'refine')
    assert meta_ref['lookahead']==0
    orig = BASE/'study/native5'
    orig.mkdir()
    path = []
    for t in range(N):
        with np.load(file_at(BASE/'refine',t)) as a:
            d = a['depth']
            assert d.shape==(4,768,768) and np.isfinite(d).all() and d.min()>=0 and d.max()<=120
            np.save(BASE/f'distance/{t:03d}.npy',d)
            path.append(a['pose'])
    np.save(orig/'pose.npy',np.stack(path).astype('f'))
    save(orig/'frozen.json',dict(pose=digest(orig/'pose.npy'),source=digest(BASE/'refine/frozen.json')))
    projection(rig)


def projection(rig):
    # Regenerate the ray table from static calibration. No simulator LUT,
    # world pose, surface labels or pre-projected source geometry is mounted.
    nominal,_,_ = roadview.samples(rig)
    table = environment.GEOM
    table.mkdir()
    np.savez(table/'lut.npz',vec=nominal,factor=np.abs(nominal).max(axis=-1))
    save(table/'index.json',dict(table=digest(table/'lut.npz'),rig=rig['mounts'].tolist(),
                                 projection='native equidistant'))
    roadview.VIEWS = road_sight.VIEWS = road_rays.VIEWS = (8,)
    roadview.run()
    for mode in ([],['roof'],['valid']):
        sys.argv[1:] = mode
        road_sight.run()
    sys.argv[1:] = []
    # There is one continuous mathematical source projection for estimated
    # ranges. No cube face ID ties in the camera-only observation model.
    cal = road_rays.CAL
    cal.mkdir()
    np.save(cal/'ties.npy',np.array([],dtype='i'))
    from pathlib import Path
    save(cal/'index.json',dict(table=digest(cal/'ties.npy'),script=digest(Path(road_rays.__file__)),
                               projection=digest(roadview.DEST/'frozen.json'),generator=digest(Path(__file__))))
    road_rays.apply()


def main():
    prepare()
    environment.generate()
    for module in (env_visibility,env_history,env_fusion,env_motion,env_recheck,env_texture,env_columns,
                   env_body,env_shift,env_shift_project,recover_samples,recover_sight,recover_faces,
                   recover_center,recover_finish,recover_consensus):
        print('starting',module.__name__,flush=True)
        if module==recover_center:
            module.run(True)
        else:
            module.run()
    save(BASE/'legacy/complete.json',dict(poses=digest(BASE/'study/native5/pose.npy'),
         sources=digest(BASE/'study/native5/frozen.json'),result=digest(recover_consensus.RESULT/'frozen.json')))
if __name__=='__main__':
    main()
