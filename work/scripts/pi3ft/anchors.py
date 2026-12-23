"""Compare a bounded sample of all four banks against sealed baseline bytes outside inference."""
from core import ROOT,RUN,read,sha,put
def check():
    result={}
    for route in ('straight','turn'):
        v=ROOT/'runs'/('pi3ft1_anchor_'+route)
        record=read(v/'network.json')
        assert record['indices']==[0,6,7,31]
        prev=ROOT/'runs'/('night01_'+route)
        for kind,base in dict(joint=prev/'joint',wide=prev/'wide',long=ROOT/'runs/phase4_4a'/route/'gpu_long',
                    depth=prev/'depth' if route=='turn' else ROOT/'runs/space01/depth').items():
            old=read(base/'frozen.json')
            assert old['weights']==record['weights']
            for t in record['indices']:
                k=f'{t:03d}.npz'
                value=sha(v/kind/k)
                assert value==old['frames'][t]==sha(base/k),(route,kind,t)
                result[f'{route}/{kind}/{t}']=value
    put(RUN/'anchors.json',result)
    print('PASS',len(result))
if __name__=='__main__':check()
