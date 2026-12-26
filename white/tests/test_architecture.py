"""Check the published vector atlas and its metadata without loading a model."""
from collections import Counter
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT/'docs/design/architecture'


class Architecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = json.loads((DIR/'trace.json').read_text())
        cls.reader = (DIR/'index.html').read_text()
        cls.sheets = ET.parse(DIR/'RealityView.drawio').getroot().findall('diagram')

    def test_model_shapes(self):
        t = self.trace
        for file, expected in t['source'].items():
            self.assertEqual(sha256((ROOT/file).read_bytes()).hexdigest(), expected, file)
        self.assertIn(t['checkpoint'], self.reader)
        self.assertEqual(len(t['weights']), 93)
        self.assertEqual(len(t['buffers']), 5)
        groups = Counter()
        for name, shape in t['weights'].items():
            prefix = name.split('.')
            key = '.'.join(prefix[:2]) if prefix[0]=='surround' else prefix[0]
            groups[key] += prod(shape)
        self.assertEqual(groups, t['groups'])
        self.assertEqual(sum(groups.values()), 21060913)
        self.assertEqual(t['outputs'], [[4,3,720,1280], [4,9,720,1280], [1,144,90,160],
                                        [4,720,1280,2], [4,720,1280]])
        for mode,n,size in [('window',4,94), ('single',1,88)]:
            calls = t[mode]
            self.assertEqual(len(calls), size)
            counts = Counter(row['name'] for row in calls)
            self.assertEqual((counts['gates'], counts['update']), (n,n))
            self.assertEqual(calls[-1]['output'], [n,9,720,1280])
            self.assertEqual(calls[-3]['output'], [n,3,720,1280])
            for row in calls:
                self.assertIn('>'+row['name']+'</text>', self.reader)

    def test_navigation(self):
        sheet_ids = [f'p{j:02}' for j in range(1,29)]
        self.assertEqual(re.findall(r'<article id="(p\d+)"', self.reader), sheet_ids)
        self.assertEqual(re.findall(r'<a href="#(p\d+)" data-no=', self.reader), sheet_ids)
        vector_pages = re.findall(r'<svg .*?</svg>', self.reader)
        self.assertEqual(len(vector_pages), len(sheet_ids))
        for raw, sheet in zip(vector_pages,self.sheets,strict=True):
            svg = ET.fromstring(raw)
            self.assertEqual(svg.get('aria-label'), sheet.get('name')[3:])
            self.assertIsNone(svg.find('.//{*}image'))
        self.assertEqual(vector_pages[-1], (DIR/'Network.svg').read_text())
        links = re.findall(r'href="../../../(white/[^"#]+)#L(\d+)"', self.reader)
        self.assertGreater(len(links), 80)
        for file,start in links:
            self.assertTrue(1<=int(start)<=len((ROOT/file).read_text().splitlines()), file)
        self.assertNotIn('private/', self.reader)
        self.assertNotRegex(self.reader, r'(?:href|src)="https?://')

    def test_master(self):
        graph = ET.parse(DIR/'Network.svg')
        nodes = graph.findall('.//{*}g[@data-key]')
        sources = {g.get('data-key'):g.get('data-from').split() for g in nodes}
        self.assertEqual(len(nodes), 48)
        self.assertEqual(set(sources), {a+str(n) for a in 'ABCDEFGH' for n in range(1,7)})
        self.assertEqual([k for k,v in sources.items() if not v], ['A1','B1'])
        self.assertEqual(sources['E5'], ['B2','H6'])
        self.assertEqual(sources['H6'], ['F2'])
        for g in nodes:
            self.assertIn(f'id="p{g.get("data-page")}"', self.reader)
        for target, inputs in sources.items():
            for source in inputs:
                self.assertIn(source, sources)
                if source>=target:
                    self.assertEqual((source,target),('H6','E5'))
        # Model RGB must depend on both inputs, and must have no path from auxiliary scores.
        ancestors = set()
        pending = ['H2']
        while pending:
            key = pending.pop()
            if key not in ancestors:
                ancestors.add(key)
                pending.extend(sources[key])
        self.assertEqual(set(sources)-ancestors, {'H3','H4','H5'})

    def test_editable_graph(self):
        groups,edges = 0,0
        for sheet in self.sheets:
            cells = sheet.findall('./mxGraphModel/root/mxCell')
            ids = {v.get('id') for v in cells}
            self.assertEqual(len(cells),len(ids))
            for cell in cells:
                for key in ('parent','source','target'):
                    if key in cell.attrib:
                        self.assertIn(cell.get(key),ids)
                if cell.get('style','').startswith('group;'):
                    groups += 1
                if cell.get('source') and cell.get('target'):
                    edges += 1
        self.assertEqual(groups,273)
        self.assertGreater(edges,120)


if __name__=='__main__':
    unittest.main()
