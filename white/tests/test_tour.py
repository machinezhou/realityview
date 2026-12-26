"""Regression checks for the offline film and explorer, without weights or a GPU."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "docs/design/architecture"
SAMPLE = HERE / "tensors"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Tour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        js = (SAMPLE / "sample.js").read_text()
        cls.sample = json.loads(js.removeprefix("globalThis.RV_SAMPLE=").strip().removesuffix(";"))
        cls.trace = cls.sample["trace"]
        cls.atlas = json.loads((HERE / "trace.json").read_text())

    def test_frozen_capture(self):
        self.assertEqual(self.trace["checkpoint"], self.atlas["checkpoint"])
        self.assertEqual(self.trace["script"], digest(ROOT/"white/diagnostics/pixel_trace.py"))
        self.assertEqual(self.sample["exporter"], digest(ROOT/"white/diagnostics/feature_tour.py"))
        self.assertEqual((self.trace["updates"], self.trace["seed"]), (0, 4127))
        self.assertEqual((self.trace["clip"], self.trace["frame"]), ("side4p059", 56))
        for name, expected in self.sample["files"].items():
            self.assertEqual(digest(SAMPLE / name), expected, name)
        calls = {op["name"]: [op["input"], op["output"]] for op in self.atlas["window"]}
        self.assertEqual({k: v[1:] for k,v in self.sample["layers"].items()}, calls)
        self.assertEqual(len(calls), 88)
        maps = self.sample["maps"]
        self.assertEqual(len(maps), 130)
        self.assertEqual(sorted(row["index"] for row in maps.values()), list(range(len(maps))))
        self.assertTrue(calls.keys() <= maps.keys())
        width,height = struct.unpack(">2I", (SAMPLE/"values.png").read_bytes()[16:24])
        self.assertEqual((width,height), (8*256, math.ceil(len(maps)/8)*144))

    def test_tap_points(self):
        pts = self.trace["points"]
        self.assertEqual(len(pts), 5)
        self.assertEqual(pts[3]["xy"], [996, 460])
        self.assertEqual(pts[3]["source"], [3, 0, 392, 306])
        self.assertEqual(pts[3]["rgb"], [92, 157, 194])
        self.assertEqual(pts[0]["xy"], [892, 532])
        for p in pts:
            self.assertTrue(p["historyValid"])
            a,b,u,v = p["source"]
            self.assertEqual([x%8 for x in p["xy"]], [4,4])
            self.assertEqual(a, 3)
            self.assertEqual([round(z) for z in p["samples"][a][b]], [u,v])
            w = p["weights"]
            self.assertEqual(w[a][b], max(max(row) for row in w))
            self.assertLess(sum(map(sum,w)), 1.)
            for i in range(4):
                for j in range(4):
                    if not p["valid"][i][j]:
                        self.assertEqual(w[i][j], 0)
                    self.assertTrue(all(abs(val)<=16 for val in p["offset"][i][j]))
            patch = [p["patch"][9-v%2+y][9-u%2+x][ch]
                     for ch in range(3) for y in range(2) for x in range(2)]
            self.assertEqual([round((val+1)*127.5) for val in p["packed"]], patch)
            self.assertEqual([round(255/(1+math.exp(-val))) for val in p["logits"]], p["rgb"])
            self.assertEqual([len(p[k]) for k in ("high","low","first","second")], [40,48,4,4])

    def test_graph_and_offline_links(self):
        nodes = ET.parse(HERE/"Network.svg").getroot().findall(".//{*}g[@data-key]")
        self.assertEqual(len(nodes), len(self.sample["graph"]))
        for g in nodes:
            self.assertEqual(self.sample["graph"][g.get("data-key")],
                             [g.get("data-from").split(), g.get("data-page"),
                              [row.text for row in g.findall(".//{*}text")][:4]])
        for name in ("story.html", "flow.html"):
            html = (HERE / name).read_text()
            self.assertIn('href="'+name+'"', (HERE / "index.html").read_text())
            for ref in re.findall(r'(?:href|src)="([^"]+)"', html):
                self.assertTrue((HERE / ref.split("#")[0]).exists(), ref)
        for path in (SAMPLE/"sample.js", *HERE.glob("*.js"), HERE/"story.html", HERE/"flow.html"):
            self.assertNotRegex(path.read_text(), r'private/|/home/|\bfetch\(|\bXMLHttpRequest\b')

    def test_separate_frozen_repair_images(self):
        old = json.loads((ROOT/"reports/white/fixer01.json").read_text())
        assets = HERE / "restore"
        self.assertEqual(digest(assets/"valcurve_058_m.png"), old["reference"][0]["m"])
        for model in ("difix","fixer"):
            rows = old["performance"][model]["measurements"]["1280"]["frames"]
            row, = [r for r in rows if r["key"]=="valcurve_058"]
            self.assertEqual(digest(assets/("valcurve_058_"+model+".png")), row["digest"])

    @unittest.skipUnless(shutil.which("node"), "JavaScript runtime unavailable")
    def test_viewer_navigation_and_scene_clock(self):
        # Stop before asynchronous asset loading, then exercise the actual mappings and renderer.
        subprocess.run(["node","-e",r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
for(const f of ['tensors/sample.js','optics.js','story.js'])require('./'+f);
globalThis.matchMedia=()=>({matches:false});
const flow=fs.readFileSync('flow.js','utf8').split('load().then(ims=>')[0];
vm.runInThisContext(flow);
assert.deepEqual(all.slice().sort(),Object.keys(graph).sort());
assert.deepEqual(all.slice().sort(),Object.keys(steps).sort());
const tapsSeen=new Set(Object.values(steps).flat());
for(const key of Object.keys(layers))assert(tapsSeen.has(key));
for(const g of groups)assert(g.ids.some(id=>steps[id].includes(g.key)));
const ims={};
for(const f of Object.keys(data.files))ims[f.split('.')[0]]={};
for(const key of tapsSeen)assert(maps[key]||ims[key]||key==='actors');
const context=new Proxy({
  createRadialGradient:()=>({addColorStop(){}}),
  drawImage:(im,...args)=>{assert(im);assert(args.every(Number.isFinite))}
},{get:(t,p)=>p in t?t[p]:()=>{}});
const canvas={width:1600,height:900,getContext:()=>context};
for(const [i,[start,title,id]] of Story.chapters.entries()){
  assert.equal(Story.indexAt(start),i);
  assert(graph[id]&&title);
}
for(let i=0;i<=Story.end*4;i++)Story.draw(canvas,ims,i/4);
Story.draw(canvas,ims,132,{wipe:.34});
"""], cwd=HERE, check=True)


if __name__ == "__main__":
    unittest.main()
