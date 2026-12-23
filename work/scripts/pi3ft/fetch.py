"""Public Argoverse 2 Sensor. Fixed scene order before inspecting images. Resume verified objects only."""
import concurrent.futures as cf
import hashlib, json, random, re, threading, time, xml.etree.ElementTree as ET
import requests
from core import DATA, ROOT, SEED, RING, COUNTS, sha, pin, put, read, room
OUT=DATA/'av2'
URL='https://argoverse.s3.amazonaws.com/'
PREFIX='datasets/av2/sensor/'
local=threading.local()

def get(key='',args=None,record=None):
    if not hasattr(local,'session'):local.session=requests.Session()
    for trial in range(6):
        try:
            endpoint=URL if trial<3 or not key else 'https://s3.amazonaws.com/argoverse/'
            r=local.session.get(endpoint+key,params=args,timeout=(10,35))
            r.raise_for_status()
            if record:
                assert len(r.content)==record[0] and r.headers['ETag'].strip('"')==record[1]
                if re.fullmatch('[0-9a-f]{32}',record[1]):
                    assert hashlib.md5(r.content,usedforsecurity=False).hexdigest()==record[1]
                return r.content
            return ET.fromstring(r.content)
        except (requests.RequestException,ET.ParseError,AssertionError,KeyError):
            if trial==5:raise
            time.sleep(2**trial)
def pages(prefix,groups=False):
    args={'list-type':'2','prefix':PREFIX+prefix}
    if groups:args['delimiter']='/'
    while True:
        doc=get(args=args)
        if groups:
            for c in doc.findall('{*}CommonPrefixes'):
                k=c.findtext('{*}Prefix').split('/')[-2]
                if re.fullmatch('[0-9a-f-]{36}',k):yield k
        else:
            for c in doc.findall('{*}Contents'):
                key=c.findtext('{*}Key')
                assert key.startswith(PREFIX+prefix)
                yield key[len(PREFIX+prefix):],[int(c.findtext('{*}Size')),c.findtext('{*}ETag').strip('"')]
        if doc.findtext('{*}IsTruncated')=='false':break
        args['continuation-token']=doc.findtext('{*}NextContinuationToken')
def plan(split,log):
    part='train' if split=='train' else 'val'
    src=part+'/'+log+'/'
    objects=dict(pages(src))
    stamps=lambda pref,ext:sorted(int(k.split('/')[-1].split('.')[0]) for k in objects if k.startswith(pref+'/') and k.endswith(ext))
    laser=stamps('sensors/lidar','.feather')
    cams={c:stamps('sensors/cameras/'+c,'.jpg') for c in RING}
    if len(laser)<146 or not all(cams.values()):return None
    first=(len(laser)-145)//2
    ticks=laser[first:first+145:6]
    images=[[min(v,key=lambda t:abs(t-l)) for v in cams.values()] for l in ticks]
    if (len(ticks)!=25 or max(abs(t-a) for t,g in zip(ticks,images) for a in g)>26_000_000
        or max(abs(t-u-600_000_000) for t,u in zip(ticks[1:],ticks))>20_000_000):return None
    keys=['calibration/egovehicle_SE3_sensor.feather','calibration/intrinsics.feather','city_SE3_egovehicle.feather']
    for t,grp in zip(ticks,images):
        keys.append(f'sensors/lidar/{t}.feather')
        keys.extend(f'sensors/cameras/{c}/{a}.jpg' for c,a in zip(RING,grp))
    assert len(set(keys))==203 and sum(objects[k][0] for k in keys)<500_000_000
    return dict(id=log,split=split,source=URL+PREFIX+src,cameras=RING,ticks=ticks,images=images,objects={k:objects[k] for k in keys})
def download(p,meta):
    d=OUT/meta['id']
    dest=d/p
    item=meta['objects'][p]
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size!=item[0]:
        dest.rename(dest.with_name(dest.name+'.partial.'+str(time.time_ns())))
    if not dest.exists():
        b=get(meta['source'][len(URL):]+p,record=item)
        with dest.open('xb') as f:f.write(b)
    assert dest.stat().st_size==item[0]
    if re.fullmatch('[0-9a-f]{32}',item[1]):
        assert hashlib.md5(dest.read_bytes(),usedforsecurity=False).hexdigest()==item[1]
    return p,sha(dest)
def main():
    OUT.mkdir(exist_ok=True)
    room(80*10**9)
    orderfile=OUT/'order.json'
    if not orderfile.exists():
        skip={p.name for p in (ROOT/'data/av2').iterdir()}
        order={}
        rng=random.Random(SEED)
        for part in ['train','val']:
            items=sorted(set(pages(part+'/',True))-skip)
            rng.shuffle(items)
            order[part]=items
        assert not set(order['train']).intersection(order['val'])
        put(orderfile,dict(train=order['train'],val=order['val'][::2],test=order['val'][1::2]))
    order=read(orderfile)
    def choose(split):
        result=[]
        for name in order[split]:
            d=OUT/name
            p=d/'plan.json'
            if p.exists():m=read(p)
            else:
                m=plan(split,name)
                if not m:continue
                d.mkdir(exist_ok=True)
                put(p,m)
            assert m['split']==split
            result.append(m)
            if split=='train':
                pending[name]=jobs.submit(fetch,m)
            if len(result)==COUNTS[split][0]:return result
        raise RuntimeError('not enough synchronized scenes')
    def fetch(m):
        d=OUT/m['id']
        hashes=dict(pool.map(lambda k:download(k,m),m['objects']))
        pin(d/'files.json',hashes)
        return m['id'],sum(v[0] for v in m['objects'].values())
    pending={}
    start=time.monotonic()
    # Catalog pagination is independent of the object transfers.
    with cf.ThreadPoolExecutor(3) as lists,cf.ThreadPoolExecutor(20) as pool,cf.ThreadPoolExecutor(3) as jobs:
        plans={split:lists.submit(choose,split) for split in ('val','test','train')}
        total=n=0
        result={}
        for split in plans:
            ms=plans[split].result()
            result[split]=[m['id'] for m in ms]
            print('catalog',split,len(ms),sum(v[0] for m in ms for v in m['objects'].values()),flush=True)
            results=(pending[m['id']].result() for m in ms) if split=='train' else jobs.map(fetch,ms)
            for name,size in results:
                total+=size;n+=1
                print(n,name,total,round(time.monotonic()-start,2),flush=True)
    assert len({v for a in result.values() for v in a})==154
    pin(OUT/'split.json',result)
if __name__=='__main__':main()
