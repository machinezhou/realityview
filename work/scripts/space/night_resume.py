"""Continue from a complete frozen projection after an interrupted CPU replay."""
from common import BASE,verify,digest,save,meta,isolate
from night_legacy import (recover_samples,recover_sight,recover_faces,
                          recover_center,recover_finish,recover_consensus)
from env_shift_project import ADD


def resume():
    isolate()
    verify(ADD)
    for module,folder in [(recover_samples,recover_samples.SAMPLES),
                          (recover_sight,recover_sight.SIGHT),
                          (recover_faces,recover_faces.FACES),
                          (recover_center,recover_center.CLEAN),
                          (recover_finish,recover_finish.FINAL),
                          (recover_consensus,recover_consensus.RESULT)]:
        if (folder/'frozen.json').is_file():
            verify(folder)
            continue
        if folder.exists():
            dest = folder.with_name(folder.name+'_partial')
            assert not dest.exists()
            folder.rename(dest)
        if module==recover_center:
            module.run(True)
        else:
            module.run()
    save(BASE/'legacy/complete.json',dict(poses=digest(BASE/'study/native5/pose.npy'),
         sources=digest(BASE/'study/native5/frozen.json'),result=digest(recover_consensus.RESULT/'frozen.json')))

if __name__=='__main__':
    resume()
