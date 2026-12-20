"""Compare the neural pair against the baseline on strictly identical rays.
The expanded layer is measured separately, including valid missing predictions."""
from collections import Counter,defaultdict
from common import BASE,verify,N,np,save,digest,file_at,cv
from night_data import PRIOR,source_class
from night_media import PAIR,SINGLE
from night_score import report


def measure():
    verify(BASE/'refine')
    stats = defaultdict(Counter)
    counts = Counter()
    receipt = {}
    for name in ('joint','wide'):
        verify(BASE/name)
    for t in range(N):
        g0 = np.load(PRIOR/f'distance/{t:03d}.npy')
        g = g0[:,::5,::5]
        with np.load(file_at(BASE/'refine',t)) as a:
            fields = a['samples']
        d = np.load(PAIR/f'distance/{t:03d}.npy')[:,::5,::5]
        b = np.load(SINGLE/f'distance/{t:03d}.npy')[:,::5,::5]
        np.testing.assert_array_equal(b,fields[0])
        valid = (g>.25)&(g<=120)
        good = (fields>0).all(axis=0)&(d>0)&valid
        counts.update(valid=int(valid.sum()),common=int(good.sum()))
        tag = source_class(t)[:,::5,::5]
        edges = np.stack([cv.dilate(z,None)-cv.erode(z,None)>.15+.06*z for z in g0])[:,::5,::5]
        for arm,p in list(zip('ABCDEJ',fields))+[('P',d)]:
            groups = {'common':good,'all':valid&(p>0),'new':valid&(p>0)&(b==0),
                      'edge':good&edges,'road':good&(tag==1),'cars':good&np.isin(tag,[14,15]),
                      'green':good&np.isin(tag,[9,23]),'building':good&(tag==3),
                      'near':good&(g<5),'far':good&(g>=20),'mid':good&(g>=5)&(g<20)}
            err = (p-g)/np.maximum(g,.25)
            for name,mask in groups.items():
                x = err[mask]
                stats[arm+'/'+name].update(n=len(x),ae=float(abs(x).sum()),hit=int((abs(x)<.1).sum()),
                   bias=float(x.sum()),mae=float(abs(p[mask]-g[mask]).sum()))
    totals = report(stats)
    save(BASE/'score/intersection.json',dict(stats=totals,count=counts,code=digest(__import__('pathlib').Path(__file__)),
                                             freeze=digest(BASE/'refine/frozen.json')))
    print(counts,[(k,v['absrel'],v['under10']) for k,v in totals.items() if k.endswith('/common')])

if __name__=='__main__':
    measure()
