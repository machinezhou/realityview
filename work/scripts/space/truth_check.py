"""Verify provenance and class partitions without starting CARLA or changing a frozen result."""
import json
from pathlib import Path
from common import ROOT, N, np, digest, file_at, meta
from paired_common import verify_video, OUT
from truth_review import TARGET, REVIEW, OLD_DIR, read_evidence, stats, trace


def check():
    reg = meta(REVIEW/'registration.json')
    assert reg['control']==digest(TARGET/'before.json')
    for k,v in meta(TARGET/'before.json').items():
        assert digest(ROOT/k)==v
    records = trace()
    assert digest(TARGET/'trace.jsonl')==reg['targets']
    assert digest(OUT/'labels.json')==reg['source']
    for stream in ['paired_02/depth','paired_02/instance_segmentation','paired_exposure/rgb']:
        ref = [json.loads(l) for l in (ROOT/'runs'/stream/'trace.jsonl').read_text().splitlines()]
        assert len(ref)==N
        for t,(r,s) in enumerate(zip(ref,records)):
            assert r['t']==s['t']==t
            np.testing.assert_allclose(r['actors'],s['actors'],rtol=0,atol=.0001)
            assert abs((r['seconds']-ref[0]['seconds'])-(s['seconds']-records[0]['seconds']))<1.e-5
    for t,h in enumerate(meta(OUT/'labels.json')['frame_hashes']):
        assert digest(file_at(OUT/'source_truth',t))==h[0]
        assert digest(file_at(TARGET,t))==records[t]['sha256']
    audit = meta(REVIEW/'audit.json')
    for k,v in audit['dependencies'].items():
        assert digest(REVIEW/(k+'.json'))==v
    for script,record,key in [('match','registration','code'),('points','matches','code'),
                               ('visibility','verification','script'),('veto','veto','code'),
                               ('gaps','gaps','code'),('review','audit','code')]:
        name = 'truth_'+script+'.py'
        actual = meta(REVIEW/(record+'.json'))[key]
        assert any(path.is_file() and digest(path)==actual for path in
                   (Path(__file__).with_name(name),REVIEW/'code'/name))
    assert verify_video(OLD_DIR/'after.mp4')==reg['result']
    assert verify_video(REVIEW/'compare.mp4')==audit['video']
    assert digest(REVIEW/'examples.png')==audit['board']
    p = read_evidence()
    result,counts = stats(p)
    assert counts==audit['counts']
    assert np.array_equal(p['clear'],p['direct'][:,5]&(p['cause']==6))
    assert np.all(p['pixel'][:,:5][p['direct'][:,:5]]<=.5)
    assert np.all(p['blind']<=((p['flags'][:,0]|p['flags'][:,1])<=3))
    recent = p['direct'][:,:3]
    step = p['t'].astype('i')[:,None]-p['hits'][:,:3]//(4*768**2)
    assert (step[:,0][recent[:,0]]==0).all()
    assert np.all((step[recent]>=0)&(step[recent]<=50))
    for t in range(N):
        mask = p['t']==t
        assert np.bincount(result[mask],minlength=3).tolist()==audit['frames'][t]
        assert len(np.unique(p['f'][mask]))==mask.sum()
    print('PASS',len(result),'pixel-times',counts['components']['total'],'components',N,'frames')


if __name__=='__main__':
    check()
