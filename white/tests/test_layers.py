"""Check the published gallery and its relationship to the frozen CARLA replay offline."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
VIEWER = ROOT / "docs/design/architecture"
GALLERY = VIEWER / "readout"
DIAGNOSTICS = ROOT / "white/diagnostics"
NEAR = set("A3 A4 B5 B6 D1 G3 G4 G5 G6".split())


class Layers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((GALLERY / "evidence.json").read_text())
        js = (VIEWER / "tensors/sample.js").read_text()
        cls.sample = json.loads(js.removeprefix("globalThis.RV_SAMPLE=").strip().removesuffix(";"))
        cls.ids = list(cls.sample["graph"])[:44]

    def test_freeze_and_separation(self):
        evidence = self.meta
        for key in ("checkpoint", "time", "updates", "seed"):
            self.assertEqual(evidence[key], self.sample["trace"][key])
        self.assertEqual(evidence["updates"], 0)
        self.assertEqual(len(set(evidence["calibration"])), 16)
        self.assertTrue(set(evidence["calibration"]).isdisjoint(evidence["split"]))
        self.assertEqual(evidence["split"], {
            "side4p059": "development", "side4p069": "development", "m5r04": "validation"})
        source = {**evidence["source"], "readout_neighbours.py": evidence["supportScript"]}
        for script, checksum in source.items():
            self.assertEqual(sha256((DIAGNOSTICS / script).read_bytes()).hexdigest(), checksum, script)

    def test_domains_and_measurements(self):
        probes = set(self.meta["stride"])
        self.assertEqual(len(probes), 22)
        self.assertEqual(self.meta["siteCounts"].keys(), probes)
        for key, n in self.meta["siteCounts"].items():
            self.assertEqual(n, 400 * (4 * 40 * 23 if key == "F5" else 8192))
        for mode, expected in [("single", probes | {"H2"}), ("neighbours", NEAR)]:
            clips = self.meta["mae"][mode]
            self.assertEqual(clips.keys(), self.meta["split"].keys())
            for scores in clips.values():
                self.assertEqual(scores.keys(), expected)
                for key, (full, region) in scores.items():
                    self.assertTrue(math.isfinite(full) and 0 <= full <= 255)
                    if key[0] in "ABD":
                        self.assertIsNone(region)
                    else:
                        self.assertTrue(math.isfinite(region) and 0 <= region <= 255)

    def test_lossless_views(self):
        # Six panels use the original captures, a verified alias or an actor plot.
        distinct = set(self.ids) - {"A1", "A2", "B1", "B3", "H1", "H2"}
        files = {key + ".webp" for key in distinct | {key + "n" for key in NEAR}}
        self.assertEqual(files, self.meta["images"].keys())
        self.assertEqual(files, {f.name for f in GALLERY.glob("*.webp")})
        sizes = {"A5": (1, 1), "A6": (32, 8), "C4": (640, 360),
                 "D6": (640, 360), "G2": (640, 360)}
        for file, checksum in self.meta["images"].items():
            data = (GALLERY / file).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), checksum, file)
            self.assertEqual(data[8:16], b"WEBPVP8L")
            packed = int.from_bytes(data[21:25], "little")
            wh = (1 + (packed & 16383), 1 + ((packed >> 14) & 16383))
            key = file[:2]
            if key in {"A3", "A4", "D1"}:
                default = (640, 640)
            else:
                default = {"C": (160, 90), "D": (320, 180)}.get(key[0], (1280, 720))
            self.assertEqual(wh, sizes.get(key, default), file)

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable")
    def test_published_routes(self):
        script = """
            global.Image = class {set src(value){ this.file=value;this.onload(); }};
            global.document = {createElement:()=>({getContext:()=>({}), file:'actors'})};
            global.Optics = {paint(){}};
            require('./readout.js');
            const {ids,load,rows,reference,neighbourhood}=Readout;
            Promise.all([...ids,'ref'].map(async id=>[
                id,(await load(id)).file,(await load(id,true)).file,
                id==='ref'?null:reference(id),rows[id]?.[1]
            ])).then(views=>console.log(JSON.stringify(views)));
        """
        views = json.loads(subprocess.check_output(["node", "-e", script], cwd=VIEWER))
        self.assertEqual([v[0] for v in views], self.ids + ["ref"])
        self.assertEqual((self.ids[0], self.ids[-1]), ("A1", "H2"))
        self.assertEqual({v[0] for v in views if v[1] != v[2]}, NEAR)
        self.assertEqual({v[0] for v in views if v[4] == "精确还原"}, {"A2", "H1"})
        routes = {v[0]: v[1] for v in views}
        for key, alias in [("A2", "A1"), ("B3", "B2"), ("H1", "H2")]:
            self.assertEqual(routes[key], routes[alias])
        for key, file, neighbour, reference, kind in views:
            if key != "ref":
                self.assertIn(reference, {"A1", "B2", "ref"})
                self.assertTrue(kind)
            if key == "B1":
                self.assertEqual(file, "actors")
            else:
                for asset in (file, neighbour):
                    self.assertTrue((VIEWER / asset).is_file(), asset)
        for name in ("layers.html", "flow.html"):
            html = (VIEWER / name).read_text()
            self.assertIn('src="readout.js"', html)
            for link in re.findall(r'(?:href|src)="([^"#]+)', html):
                self.assertTrue((VIEWER / link).is_file(), link)


if __name__ == "__main__":
    unittest.main()
