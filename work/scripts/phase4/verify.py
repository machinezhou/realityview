"""Cross-check the archived 4.1 tables, owner identities and local event windows."""
from collections import Counter
import csv
from inputs import *

RESULT=AUDIT.parent/'measure1'
MEDIA=AUDIT.parent/'review'


def read(name):
    with (RESULT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def validate():
    spec=ROOT/'work/scripts/phase3/fidelity/protocol.json'
    actors=meta(spec)[ROUTE]['actors']
    inputs=meta(AUDIT/'inputs.json')
    truth_ids={target_id:inputs['actor_ids'][index] for target_id,index in actors.values()}
    summary=meta(RESULT/'results.json')
    media=meta(MEDIA/'media.json')
    assert summary['audit']==digest(AUDIT/'frozen.json')
    assert media['inputs']==digest(RESULT/'results.json')
    for folder,files in [(RESULT,summary['files']),(MEDIA,media['assets'])]:
        for k,h in files.items():
            assert digest(folder/k)==h
    stats={(r['scope'],r['group']):r for r in read('source')}
    main=stats['native_P','all/valid']
    for scope in ('native_P','common_P','common_J'):
        for group in ('m','range','edge','joint','tag','motion','lens','radius','tangent','gray_sd',
                      'bright_neutral','other_view','J_score','P_source','plane','P_error','surface',
                      'distance_edge','phase','J_gate'):
            for name in ('valid','n','over20','over50'):
                assert sum(int(r[name]) for (s,g),r in stats.items()
                    if s==scope and g.startswith(group+'/'))==int(stats[scope,'all/valid'][name]),(scope,group,name)
    environment=next(row for row in read('target') if row['group']=='environment')
    for arm in 'AB':
        links=[r for r in read('links') if r['branch']==arm and r['group'] in ('all/valid','aux/no_valid_gt')]
        for field,count in [('correct',int(environment[arm+'_ok'])),
                            ('used',int(environment['n'])-int(environment[arm+'_holes']))]:
            assert sum(int(x[field]) for x in links)==count
    events=meta(MEDIA/'cases.json')
    ids=np.empty((51,4*PIX),'uint16')
    area=np.zeros((480,832),bool)
    area[196:221,704:768]=True
    tally=Counter()
    owners=Counter()
    glass={}
    pixels=[]
    counts=[]
    maps=np.load(RESULT/'maps.npy')
    raw=np.zeros(maps.shape,'i4')
    for t in range(N):
        with np.load(file_at(AUDIT,t)) as f:
            ids[t%51]=f['obj'].ravel()
            common5=f['common']
        p=distance(PAIR,t)
        g=distance(PRIOR,t)
        valid=(g>.25)&(g<=120)
        has=valid&(p>0)
        e=np.abs((p-g)/np.maximum(.25,g))
        # Same stored float32 ratio as the table. Compare to the mathematical threshold.
        large=e.astype('d')>.2
        extreme=e>.5
        raw[...,0]+=valid
        raw[...,1]+=has
        raw[...,2]+=large&has
        raw[...,3]+=extreme&has
        for mask,scope in [(has,'native_P'),(common5,'common_P')]:
            tally[scope,'n']+=int(mask.sum())
            tally[scope,'over20']+=int((mask&large).sum())
            tally[scope,'over50']+=int((mask&extreme).sum())
        for c,y,x in np.argwhere(has&(large!=(e>.2))).tolist():
            pixels.append(dict(t=t,lens=RIG[c],x=x,y=y,p=float(p[c,y,x]),g=float(g[c,y,x]),
                               float32_rel=float(e[c,y,x]),ratio64=abs(float(p[c,y,x])/float(g[c,y,x])-1)))
        r=summary['frames'][t]
        counts.append(dict(t=t,valid=int(valid.sum()),covered=int(has.sum()),over20=int((has&large).sum()),
                           over50=int((has&extreme).sum()),absrel=float(e[has].mean(dtype='d')),gain=r['gain'],loss=r['loss']))
        if TURN and t in (47,48,49):
            for label,sl in [('upper',np.s_[2,378:392,268:326]),('lower',np.s_[2,418:447,260:326])]:
                m=(ids[t%51].reshape(p.shape)[sl]==52395)&valid[sl]
                k=m&has[sl]
                glass[f'{t}_{label}']=dict(n=int(m.sum()),covered=int(k.sum()),
                    median_gt=float(np.median(g[sl][m])) if m.any() else None,
                    median_error=float(np.median(e[sl][k])) if k.any() else None,
                    over20=int((large[sl]&k).sum()))
        _,z,obj,tag,ego=target(t)
        zone=(z>.25)&(z<=120)&~ego
        traffic=zone&np.isin(tag,[14,15])
        expected=np.full(obj.shape,-1,'i4')
        for key,mapped in truth_ids.items():
            expected[traffic&(obj==key)]=mapped
        with np.load(file_at(RESULT,t)) as f:
            a,b=f['a'],f['b']
            shift=f['shift']
        for arm,root,state,other in zip('AB',AB,(a,b),(b,a)):
            with np.load(file_at(root/'provenance',t)) as rec:
                key,age=rec['owner'],rec['age'].astype('i4')
            assert np.array_equal((key>=0)&zone,state!=0)
            sid=ids[(t-age)%51,np.maximum(key,0)]
            match=state==3
            check=traffic&match&(expected>=0)
            owners[arm+'/traffic_ok']+=int((traffic&match).sum())
            owners[arm+'/mapped']+=int(check.sum())
            owners[arm+'/different_actor']+=int((check&(sid!=expected)).sum())
            if TURN:
                for label,region in [('all',zone),('tag23',tag==23),('bank',area&(tag==23)&(79<=t<=81))]:
                    ok=region&match
                    owners[arm+'/'+label+'_ok']+=int(ok.sum())
                    owners[arm+'/'+label+'_different_id']+=int((ok&(sid!=obj)).sum())
                    owners[arm+'/'+label+'_only']+=int((ok&(other!=3)).sum())
                    owners[arm+'/'+label+'_only_different_id']+=int((ok&(other!=3)&(sid!=obj)).sum())
            for case in events['cases']:
                if case['t']!=t:
                    continue
                q=case['v'],case['u']
                assert case[arm]==state[q] and case['instance']==obj[q] and case['tag']==tag[q]
                item=case[arm+'_owner']
                if item is None:
                    assert key[q]<0
                else:
                    assert item['t']==t-age[q] and item['instance']==sid[q]
                    assert list(RIG).index(item['lens'])*PIX+item['y']*768+item['x']==key[q]
        gain=(b==3)&(a!=3)
        assert r['gain']==gain.sum() and r['loss']==((a==3)&(b!=3)).sum()
        d=shift[gain]
        for field,m in zip(('no_pred','outside','shift5','close','mid'),
                           (d==-1,d<-1,d>5,(d>=0)&(d<=2),(d>2)&(d<=5))):
            owners['gain_'+field]+=int(m.sum())
    for k,v in tally.items():
        assert v==int(stats[k[0],'all/valid'][k[1]]),(k,v)
    for field in ('gain','loss'):
        assert sum(row[field] for row in counts)==int(environment[field])
    overall=next(row for row in read('links') if row['branch']=='B' and row['group']=='all/valid')
    for key,value in owners.items():
        if key.startswith('gain_'):
            assert int(overall[key])==value
    assert np.abs(raw-maps).sum()==len(pixels)
    if pixels:
        np.save(OUT/'maps_checked.npy',raw)
    csv_out('frames.csv',counts)
    save(OUT/'checks.json',dict(status='PASS',cases=len(events['cases']),protocol=digest(spec),
        actor_map=truth_ids,identity=owners,silver_left=glass,boundary=pixels,code=script_hashes(),
        media=digest(MEDIA/'media.json'),files={p.name:digest(p) for p in sorted(OUT.glob('*')) if p.is_file()}))
    print('PASS',ROUTE,owners,pixels,glass)


if __name__=='__main__':
    validate()
