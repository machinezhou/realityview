"""Static, offline checks on the external flow and the sealed simulation examples."""
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[2]
VIEW=ROOT/'docs/design/architecture'
HERE=VIEW/'scene'
CODE=ROOT/'white/diagnostics'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path,label):
    return json.loads(path.read_text().removeprefix('globalThis.'+label+'=').strip().removesuffix(';'))


class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim=load(HERE/'catalog.js','RV_SIM')
        cls.examples=load(HERE/'examples/catalog.js','RV_CASES')
        cls.trace=load(VIEW/'tensors/sample.js','RV_SAMPLE')['trace']

    def test_assets_and_sources(self):
        for folder,data in ((HERE,self.sim),(HERE/'examples',self.examples)):
            self.assertEqual(data['exporter'],digest(CODE/'scene_views.py'))
            self.assertEqual(set(data['files']),{p.name for p in folder.glob('*.webp')})
            for name,h in data['files'].items():
                self.assertEqual(digest(folder/name),h)
                self.assertEqual((folder/name).read_bytes()[8:16],b'WEBPVP8L')
        self.assertEqual(self.sim['report'],self.examples['archived'])
        self.assertEqual(self.sim['weights'],self.trace['checkpoint'])
        self.assertEqual(self.sim['frame'],self.trace['frame'])
        self.assertEqual(self.examples['generator'],digest(CODE/'scene_examples.py'))
        self.assertEqual(self.examples['source'],digest(CODE/'distance_pairs.py'))
        for name,h in self.examples['baseline'].items():
            self.assertEqual(h,digest(CODE/name))

    def test_portable_simulation_bundle(self):
        inventory={HERE/'classes.json'}
        for folder,data in ((HERE,self.sim),(HERE/'examples',self.examples)):
            inventory.add(folder/'catalog.js')
            inventory.update(folder/name for name in data['files'])
        self.assertEqual(inventory,{p for p in HERE.rglob('*') if p.is_file()})
        for path in inventory:
            self.assertFalse(path.is_symlink())
            if path.suffix!='.webp':
                self.assertNotRegex(path.read_text(),r'private/|/home/|file://|https?://|RV_PARK')
        for name in self.examples['wheels']['geometry']:
            self.assertEqual(Path(name).parts[0],'white')
            self.assertNotIn('..',Path(name).parts)
        for file in ('flow.html','layers.html'):
            self.assertIn('href="scene.html"',(VIEW/file).read_text())
        self.assertIn('(architecture/scene.html)',(VIEW.parent/'README.md').read_text())

    def test_actor_inventory(self):
        record=json.loads((HERE/'classes.json').read_text())
        self.assertEqual(record['source'],digest(CODE/'scene_classes.py'))
        self.assertEqual(record['scenery'],digest(ROOT/'white/scenery.py'))
        overview=record['summary']
        groups=overview['splits'].values()
        self.assertEqual(sum(v['frames'] for v in groups),45200)
        self.assertEqual(overview['assets'],{self.examples['parts']['asset']:452})
        self.assertTrue(all(set(g['others'])=={'sedan'} for g in groups))
        self.assertEqual(sum(g['others']['sedan'] for g in groups),44900)
        self.assertEqual(sum(v['visible']['guardrail'] for v in groups),22512)
        self.assertEqual(sum(self.sim['classes']),1280*720)
        self.assertEqual(self.sim['classes'][10],16772)

    def test_wheel_and_input_checks(self):
        parts=self.examples['parts']
        self.assertEqual(parts['renderer'],digest(ROOT/'white/geometry.py'))
        self.assertEqual(parts['source'],digest(CODE/'vehicle_parts.py'))
        self.assertEqual(parts['image'],self.examples['files']['parts.webp'])
        self.assertEqual(set(parts['verified']),{'normal','instance','z','semantic'})
        self.assertEqual(set(parts['frames']),{'056','057','058','059'})
        car=parts['frames']['056']
        self.assertEqual([car[k] for k in ['point','Wheel_FL','Wheel_RL','Wheel_FR','Wheel_RR']],[1,1040,1033,0,0])
        wheels=self.examples['wheels']
        self.assertEqual(wheels['plan']['source'],digest(CODE/'wheel_response.py'))
        for path,h in wheels['geometry'].items():
            self.assertEqual(digest(ROOT/path),h)
        self.assertEqual(wheels['plan']['updates'],0)
        self.assertEqual(wheels['plan']['weights'],self.sim['weights'])
        self.assertEqual(wheels['wheel']['pixels'],car['Wheel_FL']+car['Wheel_RL'])
        self.assertTrue(wheels['changed'])
        point=self.trace['points'][0]
        self.assertEqual(point['xy'],[892,532])
        self.assertEqual(wheels['original'],point['rgb'])
        self.assertEqual(wheels['reference'],point['gt'])
        self.assertLess(self.sim['wheel']['cameras'][3][1],0)
        self.assertGreater(self.sim['wheel']['cameras'][4][1],0)
        self.assertEqual(self.sim['hint'],self.sim['label'])
        self.assertEqual(len(self.sim['hint']),8)
        for clip,row in self.sim['review'].items():
            self.assertEqual(row['white']['label'],0)
            self.assertEqual(len(row['white']['signed']),3)
            values=wheels['clips'][clip]
            self.assertGreater(values['wheel']['delta'],0)

    def test_ranges(self):
        for key,a,b in [('building',3,65),('vegetation',25,170),('background',28,235),('marking',25,0)]:
            row=self.examples['results'][key]['100']
            self.assertEqual((row['aligned']['positive'],row['aligned']['reverse']),(a,b))
            self.assertEqual(a+b+row['excluded'],row['total'])

    def test_offline_links(self):
        for href in re.findall(r'(?:href|src)="([^"]+)"',(VIEW/'scene.html').read_text()):
            self.assertTrue((VIEW/href).is_file(),href)

    @unittest.skipUnless(shutil.which('node'),'JavaScript runtime unavailable')
    def test_offline_steps(self):
        subprocess.run(['node','-e',r"""
const assert=require('node:assert/strict'),fs=require('node:fs');
for(const f of ['tensors/sample.js','scene/catalog.js','scene/examples/catalog.js','scene_steps.js'])require('./'+f);
const g=sceneSteps(RV_SIM,true),generated=new Set(['rig','map','vehicles','registry','grid','planes','batch','fishPoint','targetPoint']);
assert.deepEqual(g.map(x=>x.id),['P1','P2','P3','S1','S2','S3','X','M','V']);
assert.equal(g.flatMap(x=>x.items).length,40);
for(const group of g)assert(Object.hasOwn(RV_SAMPLE.graph,group.link),group.link);
const renderer=g.find(x=>x.id==='M').items;
assert.equal(renderer[1].value,RV_SAMPLE.trace.points[0].source.slice(2).join(', '));
assert.equal(renderer[2].value,'37.25 → 0.04');
assert.equal(renderer[3].value,'6.37% → 5.21%');
assert.equal(g.at(-1).items[2].value,'28 / 263');
for(const {items} of g)for(const {a,b,text,value} of items){
  assert(text&&value);
  for(let [key] of [a,b]){
    if(generated.has(key))continue;
    key=key.replace(/^area-/,'');
    assert(['tensors/','scene/','scene/examples/'].some(p=>fs.existsSync(p+key+'.webp')),key);
  }
}
"""],cwd=VIEW,check=True)


if __name__=='__main__':
    unittest.main()
