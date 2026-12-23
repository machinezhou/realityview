"""Launch the input reader from an empty root with explicit read-only file mounts."""
from pathlib import Path
import json,subprocess,sys
from input_only import digest

def test(d):
    root=Path.cwd()
    index=d/'inputs.json'
    data=json.loads(index.read_text())
    assert digest(index)==json.loads((d/'audit.json').read_text())['inputs']
    manifest=json.loads((d/'manifest.json').read_text())
    review=json.loads((d/'review.json').read_text())
    src=Path(manifest['source'])
    cmd=['bwrap','--die-with-parent','--unshare-pid','--unshare-net','--new-session','--clearenv',
         '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','HOME','/tmp','--tmpfs','/tmp',
         '--dev','/dev','--proc','/proc','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib',
         '--symlink','usr/lib64','/lib64']
    def bind(p):
        path=root/p
        assert path==path.resolve() and path.is_relative_to(root)
        cmd.extend(['--ro-bind',str(path),str(path)])
    for name in ('white11','g3_carla'):bind(Path('.conda/envs')/name)
    bind(Path('white/input_only.py'))
    bind(index)
    assert Path(data['static'])==d/'input/static.json'
    bind(Path(data['static']))
    for i,item in enumerate(data['frames']):
        for key,expected,sha in [('sr',d/'input'/f'{i:03}.json',item['sr_sha']),
                                 ('geometry',d/'input'/f'{i:03}.npz',manifest['frames'][i]['geometry']),
                                 ('fish',src/f'{i:03}_fish.npy',review[i]['fish'])]:
            assert Path(item[key])==expected and digest(expected)==sha
            bind(expected)
        for suffix in ('gt.npy','witness.npy','labels.json','optical2.json','ego2.json'):
            assert (src/f'{i:03}_{suffix}').is_file()
    cmd.extend(['--chdir',str(root),sys.executable,'-IB','white/input_only.py',str(index)])
    return json.loads(subprocess.check_output(cmd))

if __name__=='__main__':
    for name in sys.argv[1:]:print(name,json.dumps(test(Path(name))),flush=True)
