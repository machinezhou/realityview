"""Deterministic stage 2.3 batches, with a disk guard and no overwrite."""
import os,json,subprocess as sp,sys,time,socket,shutil
from pathlib import Path
root=Path('runs/s23')
old=['multi02','multi06','multi07','multi05','multi07']
pilot=['s23p01','s23b02','s23c03','s23d04']
models=['tesla.model3','audi.tt','lincoln.mkz_2020','dodge.charger_2020']
colors=['200,30,20','40,105,180','210,185,120','215,220,225','100,155,80','55,55,60']
pairs=[['right','brake','light','empty'],['left','right','brake','light','missing'],
       ['left','brake','light','empty'],['left','right','brake','empty','missing'],['left','right']]
def jobs():
    for i in range(5):
        town=f'Town{i+1:02}'
        types=['straight','curve','bend','stop','free','curve','straight','stop','bend','curve','free','straight','stop','curve','free','straight','straight']
        if i in (2,3):types[-1]='merge'
        if i==3:types[-2]='slope'
        if i==4:types=['straight','curve','merge','free','stop','bend']
        for j in range(4 if i<4 else 2):
            events=[]
            for k,f in enumerate(types):
                if k%4!=j and not (i==4 and k%2==j):continue
                if i==4 and k%2!=j:continue
                base=f'm{i+1}r{k:02}'
                speed=dict(straight=.46,curve=.38,bend=.4,free=.64,stop=.32,merge=.45,slope=.49)[f]
                gap=(28 if f=='merge' else (32 if f=='stop' else 20+(i+k*3)%12))
                alt=[12,30,55,70,38][(k+i)%5]
                mode='traffic'+str((k+i)%3)
                if k<len(pairs[i]):mode='off'
                elif k in (7,14):mode='empty'
                row=[base,f+'_'+base,speed,gap,alt,(i*25+k*17)%91,[0,0,40,0,75][(k+2*i)%5],mode]
                events.append(row)
                if k<len(pairs[i]):
                    variation=pairs[i][k]
                    if variation=='missing':continue
                    other=row.copy()
                    other[0]+='_'+variation
                    if variation=='light':other[4]=65 if alt<40 else 10
                    else:other[-1]=variation
                    events.append(other)
            yield town,i,j,dict(model=models[(j+i)%4],color=colors[(j+2*i)%6],events=events)
def ports():
    for _ in range(120):
        try:
            for p in (2200,2201,2202,8200):
                with socket.socket() as s:s.bind(('127.0.0.1',p))
            return
        except OSError:time.sleep(1)
    raise RuntimeError('CARLA port unavailable')
def collect():
    limit=json.loads(Path('work/configs/resource_limits.json').read_text())['project_disk_bytes']
    for town,i,j,b in jobs():
        prefix=f's23m{i+1}b{j}'
        valid=root/(prefix+'.json')
        if valid.exists():continue
        used=[Path('runs',old[i]+'_'+town)]
        if i<4:used.append(Path('runs',pilot[i]))
        used.extend(Path(json.loads(p.read_text())['directory']) for p in sorted(root.glob(f's23m{i+1}b*.json')))
        b['avoid']=[str(p/'tracks.json') for p in used]
        for attempt in range(3):
            dst=Path('runs',prefix+str(attempt))
            if dst.exists():
                if (dst/'tracks.json').exists():b['avoid'].append(str(dst/'tracks.json'))
                continue
            reserve=10**10
            assert int(sp.check_output(['du','-sB1','.']).split()[0])+reserve<limit and shutil.disk_usage('.').free>reserve
            ports()
            print(dst,flush=True)
            log=root/(dst.name+'.log')
            with log.open('x') as f:
                r=sp.run([sys.executable,'-B','white/capture.py'],env=dict(os.environ,WHITE_MAP=town,RV_BATCH=json.dumps(b),RV_CAPTURE_PATH=str(dst.resolve())),stdout=f,stderr=sp.STDOUT)
            if r.returncode:
                if (dst/'tracks.json').exists() and ('assert_allclose' in log.read_text() or 'no ground' in log.read_text()):
                    b['avoid'].append(str(dst/'tracks.json'))
                    continue
                raise RuntimeError(log)
            for row in b['events']:
                assert len(list((dst/row[0]).glob('*_gt.npy')))==100
            valid.write_text(json.dumps(dict(directory=str(dst),batch=b),indent=2))
            break
        else:raise RuntimeError(prefix)
if __name__=='__main__':collect()
