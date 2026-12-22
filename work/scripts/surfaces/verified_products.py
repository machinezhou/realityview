"""Materialize only source choices accepted before scoring."""
from products import *
pin(here/'verified_products.py')
proof=meta(pin(data/'votes/freeze.json'))
assert proof['lookahead']==0
for k,h in proof['code'].items():pin(ROOT/k,h)
for k,h in proof['inputs'].items():pin(data/k/'freeze.json',h)
original=products
def products(t,arm):
    name,rec=next(original(t,arm))
    yield name,rec
    row=proof['records'][arm][t]
    with np.load(pin(data/f'votes/{arm}_{t:03d}.npz',row['sha'])) as f:
        pick=f['policy']
    with np.load(pin(file_at(data/arm,t),traces[arm][t]['sha'])) as file:
        idx,s,h,k,rgb=[file[n] for n in ('f','s','h','k','rgb')]
    for i,which in enumerate(options[1:],1):
        mask=pick>=i
        flat=idx[mask]
        assert len(flat)==row[which]
        im,z,owner,age=[x.copy() for x in rec]
        assert (owner.flat[flat]>=0).all() and np.all(z.flat[flat]>s[mask])
        assert (h[mask]>0).all() and (h[mask]<=min(t,50)).all()
        im.reshape(-1,3)[flat]=rgb[mask]
        z.flat[flat],owner.flat[flat],age.flat[flat]=s[mask],k[mask],h[mask]
        yield name+'_'+which,(im,z,owner,age)
