"""Town02 matched 1280-only fit. Replay archived weights before enabling optimization."""
from overfit import *
from overfit_tail import restore
from res_eval import Adapter
import csv,types
old=Path('runs/memorize02')
tail=Path('runs/memorize03')
capture=Path('runs/res_straight01')
kinds=('one','four','video')

def adapted(rig):
    net=model(rig,'full')
    for m in ('observe','context'):setattr(net,m,types.MethodType(getattr(Adapter,m),net))
    return net

def dataset(out,large):
    cfg=read(old/'config.json')
    clip=cfg['clip']
    assert SEED==cfg['seed'] and sha(Path('white/overfit.py'))==cfg['source']['white/overfit.py']
    assert sha(Path('runs/light_eval01/straight.json'))==cfg['light']
    src=Path(clip['source'])
    records=read(capture/'records.json')
    assert len(records)==100 and sha(pair('straight')/'manifest.json')==clip['geometry']
    manifest=read(pair('straight')/'manifest.json')
    stream=Clips([clip])
    data=[]
    for j in range(25):
        x,y=stream[j]
        sem=[]
        new=[]
        for t in range(4*j,4*j+4):
            row=clip['frames'][t]
            assert sha(src/f'{t:03}.json')==row[2]==records[t]['raw']
            for k,h in row[3].items():assert sha(src/f'{t:03}_{k}')==h
            assert sha(pair('straight')/'input'/f'{t:03}.npz')==manifest['frames'][t]['geometry']
            p=Path(f'runs/visibility02/straight/{t:03}.npz')
            assert sha(p)==cfg['labels'][str(p)]
            with np.load(p) as z:sem.append(z['semantic'])
            if large:
                path=capture/f'{t:03}_1280.npy'
                assert sha(path)==records[t]['1280']
                new.append(np.load(path))
        if large:x=(torch.from_numpy(np.stack(new)),*x[1:])
        data.append((x,y,torch.from_numpy(np.stack(sem))))
    sources = [p for folder in (Path('white'), Path('white/diagnostics')) for p in folder.glob('*.py')]
    save(out/'config.json',dict(seed=SEED,source={str(p):sha(p) for p in sources},
        archive=sha(old/'config.json'),records=sha(capture/'records.json'),rig=cfg['rig'],gpu=torch.cuda.get_device_name(),torch=torch.__version__))
    return data,cfg['rig']

@torch.no_grad()
def verify(out):
    batches,rig=dataset(out,False)
    report={}
    for kind in kinds:
        root=old if kind=='video' else tail
        data=batches if kind=='video' else [device(batches[10],kind=='one')]
        row=next(csv.DictReader((old/kind/'curve.csv').open()))
        torch.manual_seed(SEED)
        init=adapted(rig)
        x,y,sem=device(batches[int(row['clip'])]) if kind=='video' else data[0]
        with torch.autocast('cuda',torch.bfloat16):pred=init(x)
        initial=float(objective(pred,y,sem,False))
        loss_delta=abs(initial-float(row['loss']))
        print(kind,'init loss',loss_delta,flush=True)
        assert loss_delta<1e-5
        net=restore(root,kind,rig)
        init.load_state_dict(net.state_dict(),strict=True)
        reference=read(root/kind/'final.json')
        val=evaluate(init,data,kind,out,kind)
        diff=np.abs(np.array(reference['frames'])-np.array(val['frames'])).max(0)
        photo=np.abs(np.array(Image.open(root/kind/'final.png'),float)-np.array(Image.open(out/(kind+'.png')),float))
        print('replay',diff,photo.mean(),flush=True)
        assert diff[0]<.01 and diff[2]<.001 and photo.mean()<.01
        report[kind]=dict(max_diff=diff.tolist(),png_mae=float(photo.mean()),initial_loss_delta=loss_delta,weights=sha(root/kind/'final.pt'))
    save(out/'verified.json',report)
if __name__=='__main__':
    torch.set_num_threads(2)
    verify(Path(sys.argv[1]))
