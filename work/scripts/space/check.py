"""Frozen-only reverse visibility diagnostic, provenance tests and delivery verification."""
import json
from pathlib import Path
import subprocess
from collections import Counter
import math
from numba import njit
from common import (BASE,ROOT,N,cv,np,digest,meta,save,camera,frame,file_at,verify)
from paired_environment import read_gt
from paired_assess import masks
from paired_common import FC
from assess import SRC


@njit(cache=True)
def visible(rays,z,ids,mounts,origin,ranges,labels,focal):
    # This calculation needs the hidden target. It NEVER writes geometry or colour.
    count = np.zeros(z.shape,'uint8')
    width = ranges.shape[-1]
    for y in range(z.shape[0]):
        for x in range(z.shape[1]):
            d = z[y,x]
            if d>=120 or d<=.25:
                continue
            for j in range(4):
                dx = origin[0]+d*rays[y,x,0]-mounts[j,0,3]
                dy = origin[1]+d*rays[y,x,1]-mounts[j,1,3]
                dz = origin[2]+d*rays[y,x,2]-mounts[j,2,3]
                a = dx*mounts[j,0,0]+dy*mounts[j,1,0]+dz*mounts[j,2,0]
                b = dx*mounts[j,0,1]+dy*mounts[j,1,1]+dz*mounts[j,2,1]
                c = dx*mounts[j,0,2]+dy*mounts[j,1,2]+dz*mounts[j,2,2]
                h = math.sqrt(a*a+b*b)
                theta = math.atan2(h,c)
                r = math.sqrt(h*h+c*c)
                if theta*focal>=width/2:
                    continue
                u = round((width-1)/2+theta*focal*a/max(h,1.e-8))
                v = round((width-1)/2+theta*focal*b/max(h,1.e-8))
                if not (0<=u<width and 0<=v<width):
                    continue
                if ids[y,x]==labels[j,v,u] and abs(r-ranges[j,v,u])<=max(.20,.02*r):
                    count[y,x] += 1
    return count


def opportunity():
    rig = camera()
    angle = rig['mid']
    y,x = np.mgrid[:480,:832].astype('f')
    grid = np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(rig['mid_k']).T@angle[:3,:3].T
    report = {}
    hashes = meta(SRC/'labels.json')['frame_hashes']
    for t in range(N):
        gt = read_gt(t,hashes)
        source = file_at(SRC/'source_truth',t)
        assert digest(source)==hashes[t][0]
        with np.load(source) as a:
            counts = visible(grid,gt['z'],gt['id'],rig['mounts'],angle[:3,3],a['d'],a['instance'],FC)
        regs = masks(gt)
        regs['line'] = gt['class']==24
        regs['vegetation'] = gt['class']==9
        with np.load(file_at(BASE/'study/native',t)) as p,np.load(file_at(BASE/'study/native5',t)) as hist:
            v = hist['votes']
            oid = p['owner']
            d = p['z']
            valid = (oid>=0)&((v&1)>0)&((v&4)==0)
        with np.load(source) as a:
            correct = valid&(abs(gt['z']-d)<=np.maximum(.2,.02*gt['z']))&(a['instance'].ravel()[oid]==gt['id'])
        for name,region in regs.items():
            if name=='ego':
                continue
            zone = region&regs['scene']
            report.setdefault(name,Counter()).update(n=int(zone.sum()),visible=int((zone&(counts>0)).sum()),
                  multiple=int((zone&(counts>=2)).sum()),hit=int((zone&(counts>0)&correct).sum()),
                  outside=int((zone&(counts==0)&correct).sum()))
    return report


def inspect_page(path):
    doc = (path/'index.html').read_text()
    config = json.loads(doc.split('const data=')[1].split(';\nconst $')[0])
    clips = config['clips']
    checks = {}
    for name,(_,rel) in clips.items():
        p = path/rel
        times = next((s['times'] for s in config['pages'] if name in s.get('options',[])),config.get('times'))
        assert times
        record = subprocess.check_output(['ffprobe','-loglevel','error','-show_entries',
                    'frame=best_effort_timestamp_time','-select_streams','v:0','-of','json',str(p)])
        stamps = [float(a['best_effort_timestamp_time']) for a in json.loads(record)['frames']]
        np.testing.assert_allclose(stamps,times,rtol=0,atol=.00002)
        checks[rel] = digest(p)
    script = doc.split('<script>')[1].split('</script>')[0]
    stub = """
const assert=require('node:assert/strict');
const dom={};function element(){return {style:{},children:[],value:'1',readyState:1,pause(){},
appendChild(v){this.children.push(v)},replaceChildren(){this.children=[]},setAttribute(){}}}
const document={createElement:element,getElementById(k){return dom[k] ||= element()},addEventListener(){}};
"""
    tests = """
for (let i=0;i<data.pages.length;i++){
 change(i);assert.strictEqual(players.length,4);
 for(const [k] of page.events||data.events){seek(k);assert.strictEqual(frameAt(players[0].currentTime),k)}
 $('pair').onclick();assert.strictEqual(players.length,2);$('pair').onclick();
 for(const k of [0,times.length-1]){seek(k);assert.strictEqual(frameAt(players[0].currentTime),k)}
}
"""
    subprocess.run(['node'],input=stub+script+tests,text=True,check=True)
    return checks


def check_history():
    result = {}
    for arm in ['native','matched','visual','ground']:
        raw = BASE/('study' if arm in ('native','matched') else 'depth')/arm
        verify(raw)
    for name in ['study/native5','study/matched5','study/visual5','study/ground5',
                 'product/visual5','product/visual20','product/visual50']:
        path = BASE/name
        m = verify(path)
        assert digest(path/'pose.npy')==m['pose']
        for t in range(N):
            with np.load(file_at(path,t)) as a:
                assert np.all((a['age']>0)&(a['age']<=min(m['window'],t)))
                if name.startswith('product/') and m['window']==50:
                    with np.load(file_at(BASE/'product/visual20',t)) as b:
                        s = a['age']<=20
                        for key in ('flat','owner','age','z','bgr'):
                            np.testing.assert_array_equal(b[key],a[key][s])
        result[name] = digest(path/'frozen.json')
    return result


if __name__=='__main__':
    checks = inspect_page(BASE)
    history = check_history()
    result = opportunity()
    for k,v in result.items():
        print(k,dict(v),round(v['visible']/v['n']*100,2))
    save(BASE/'validation.json',dict(sha=checks,history=history,opportunity=result,
                                    script=digest(Path(__file__)),page=digest(BASE/'index.html')))
