"""Verify seals and compile the two independent clips. Keep large inputs and clips local."""
from pathlib import Path
from collections import Counter
import csv
from core import RUN,ROOT,DATA,sha,read,put
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def sums(records,omit):
    acc=Counter()
    for row in records:
        for k,v in row.items():
            if k not in omit:acc[k]+=float(v)
    return {k:(int(v) if v.is_integer() else v) for k,v in acc.items()}
def compile_summary():
    train=RUN/'train'
    done=read(train/'complete.json')
    assert done['steps']==4000 and done['windows']==8000
    setup=read(train/'setup.json')
    assert sha(train/'setup.json')==done['setup'] and sha(train/'steps.csv')==done['log']
    assert setup['manifest']==sha(DATA/'manifest.json') and setup['data_order']==sha(train/'order.json')
    assert all(sha(Path(__file__).parent/k)==h for k,h in setup['code'].items())
    for c in done['checkpoints']:
        assert sha(train/c['head'])==c['weights']
        assert sha((train/c['head']).with_suffix('.pt'))==c['optimizer']
    v=read(RUN/'validation/selection.json')
    assert v['source']==sha(train/'complete.json') and v['windows']==sha(RUN/'validation/windows.csv')
    step=v['selected']
    chosen,=[x for x in done['checkpoints'] if x['step']==step]
    historical=read(ROOT/'reports/phase4/follow8.json')['references']['mixlocal']
    details={};allrows={k:[] for k in ['frames','source','transitions','source_by_frame','temporal']}
    for route in ['straight','turn']:
        out=RUN/route/'score'
        prod=ROOT/'runs'/('follow8_pi3ft1_'+route)
        rec=read(out/'trace.json')
        assert rec['status']=='PASS' and rec['frames']==101 and rec['route']==route
        assert rec['video']==sha(out/'comparison.mp4') and rec['diagnostic']==sha(out/'reference.mp4')
        assert rec['score']==sha(Path(__file__).with_name('score.py'))
        net=read(prod/'network.json')
        assert net['weights'][-1]['sha256']==chosen['weights']
        assert net['weights'][-1]['selection']==sha(RUN/'validation/selection.json')
        for b in ['joint','long','depth','wide']:
            assert read(prod/b/'frozen.json')['weights']==net['weights']
        sealed=read(prod/'result.json')
        assert sealed['source']==sha(prod/'source.json') and sealed['video']==sha(prod/'follow_8m.mp4')
        assert read(prod/'source.json')['policy']=='mixlocal'
        details[route]=dict(source=sealed['source'],product=sha(prod/'result.json'),score=sha(out/'trace.json'),
          comparison=rec['video'],network=sha(prod/'network.json'),files={})
        for k in allrows:
            p=out/(k+'.csv')
            details[route]['files'][k]=sha(p)
            allrows[k].extend(dict(route=route,**row) for row in rows(p))
    summary={}
    for route in ['straight','turn','all']:
        r={k:[x for x in y if route=='all' or x['route']==route] for k,y in allrows.items()}
        result={}
        for k in ['frames','source']:
            result[k]={}
            for g in sorted(set(x['group'] for x in r[k])):
                result[k][g]={}
                for arm in ['original','updated']:
                    part=[x for x in r[k] if x['arm']==arm and x['group']==g]
                    result[k][g][arm]=sums(part,('group','arm','t','route'))
        result['temporal']={a:sums([x for x in r['temporal'] if x['arm']==a],('arm','t','route')) for a in ('original','updated')}
        result['overlap']=sums(r['transitions'],('route','t'))
        changes=[int(x['gain'])-int(x['loss']) for x in r['frames'] if x['group']=='environment' and x['arm']=='updated']
        assert len(changes)==(202 if route=='all' else 101)
        result['improved']=sum(x>0 for x in changes)
        result['declined']=sum(x<0 for x in changes)
        result['equal']=sum(x==0 for x in changes)
        if route!='all':result['best_worst']=[changes.index(max(changes)),changes.index(min(changes))]
        for g,a in result['frames'].items():
            b,f=a['original'],a['updated']
            assert b['n']==f['n'] and f['correct']-b['correct']==f['gain']-f['loss']
        summary[route]=result
    assert all(summary['all']['frames']['environment']['original'][k]==v for k,v in historical.items())
    times={}
    for p in sorted((RUN/'logs').glob('*/execution.json')):
        entry=read(p)
        times[p.parent.parent.name+'/'+p.parent.name]=[entry.get('exit_code'),entry.get('elapsed_s')]
    for route in ('straight','turn'):
        e=read(ROOT/'runs'/('follow8_pi3ft1_'+route)/'logs/render/execution.json')
        times['render_'+route]=[e['exit_code'],e['elapsed_s']]
    return dict(training=done,setup=setup,validation=v,receipts=details,clips=summary,times=times,
        dataset=dict(train=[140,60],validation=[7,3],test_sealed=[7,3]),anchors=sha(RUN/'anchors.json'))
if __name__=='__main__':
    doc=compile_summary()
    dest=ROOT/'reports/phase4/pi3ft1.json'
    put(dest,doc)
    print('PASS',sha(dest))
