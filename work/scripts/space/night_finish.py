"""Join two named chapters and validate all local review links offline."""
import csv
import json
import subprocess
import time
from common import N,ROOT,cv,np,digest,save,meta
from paired_common import verify_video

OUT = ROOT/'runs/night01'
SITES = [ROOT/('runs/night01_'+route) for route in ('straight','turn')]


def chapters(folder,clip,name):
    # No interpolated frames. A caption above each pair of source panels
    # identifies the hard boundary between two separate 101-frame runs.
    from night_media import title
    path = OUT/name
    samples = []
    enc = None
    for branch,caption in zip(SITES,['01     Town02  /  直行与货车','02     Town01  /  右转与会车']):
        cap = cv.VideoCapture(str(branch/folder/(clip+'.mp4')))
        for t in range(N):
            ok,im = cap.read()
            assert ok
            h,w = im.shape[:2]
            band = title((caption+('     /     纯视觉  ·  8 米' if clip=='follow' else ''),),w)
            if enc is None:
                enc = subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo',
                    '-s',f'{w}x{h+44}','-pix_fmt','bgr24','-r','10','-i','-','-c:v','libx264',
                    '-pix_fmt','yuv420p','-crf','14','-preset','veryfast','-threads','4',
                    '-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
            enc.stdin.write(band.tobytes())
            enc.stdin.write(im.tobytes())
            if t in (0,22,40,41,42,47,48,49,64,80,94,100):
                samples.append(cv.resize(im,(832,262) if w==1664 else (416,240),interpolation=cv.INTER_AREA))
        assert not cap.read()[0]
        cap.release()
    enc.stdin.close()
    assert enc.wait()==0
    times = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                    '-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)]))['frames']
    np.testing.assert_allclose([float(k['best_effort_timestamp_time']) for k in times],np.arange(2*N)/10)
    for i in range(4):
        cv.imwrite(str(OUT/f'{name[:-4]}_{i}.jpg'),np.vstack(samples[i*6:i*6+6]))
    return digest(path)


def run():
    checks = {}
    for site in SITES:
        for folder in ('review','delivery','recheck','evaluation','screen','release','result'):
            record = meta(site/folder/'result.json')
            assert len(record['frames'])==N
            for key,h in record['videos'].items():
                p = site/folder/(key+'.mp4')
                assert h==verify_video(p)
                checks[str(p.relative_to(ROOT))]=h
        for kind in ['refine','joint','wide']:
            record = meta(site/kind/'frozen.json')
            assert record['lookahead']==0
    for site,old in zip(SITES,('space01','transfer01_turn')):
        assert digest(site/'delivery/before.mp4')==digest(ROOT/'runs'/old/'study/recovery_replay8/after.mp4')
    for tag,name in [('visual','comparison'),('ideal','research'),('follow','final')]:
        checks[tag] = chapters('result',tag,name+'_8m.mp4')
    save(OUT/'videos.json',checks)
    print(len(checks),'verified timelines')


def resources():
    entries = {}
    for path in sorted((ROOT/'runs').glob('night*/logs/*/execution.json')):
        if path.parts[-4] not in ['night'+prefix+'_'+route for prefix in ['01','_single','_pair']
                                 for route in ('straight','turn')]:
            continue
        e = meta(path)
        with (path.parent/'resources.csv').open() as f:
            rows = list(csv.DictReader(f))
        peak = max((int(r['gpu_used_mib']) for r in rows if r['gpu_used_mib'].strip()),default=0)
        entries[str(path.parent.relative_to(ROOT/'runs'))]=dict(wall=e.get('elapsed_s'),code=e.get('exit_code'),
              first=e['started_unix'],last_sample=float(rows[-1]['elapsed_s']) if rows else None,gpu=peak,
              manifest=digest(path))
    paths = [ROOT/'runs'/('night'+prefix+'_'+route) for prefix in ['01','_single','_pair']
                                 for route in ('straight','turn')]+[OUT]
    def size(p):
        return int(subprocess.check_output(['du','-sB1',str(p)]).split()[0])
    storage = {p.name:size(p) for p in paths}
    temporary = sum(size(p/'tmp') for p in paths if (p/'tmp').exists())
    stats = dict(tasks=entries,bytes=storage,temporary=temporary,project=size(ROOT),
                 elapsed=time.time()-min(e['first'] for e in entries.values()),
                 peak=max(e['gpu'] for e in entries.values()))
    save(OUT/'usage.json',stats)
    print('seconds from first run, peak MiB, bytes',stats['elapsed'],stats['peak'],sum(storage.values()))
if __name__=='__main__':
    run()
    resources()
