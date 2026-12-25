"""Stage 2.4 count, split, scheduling and window invariants. No model or simulator."""
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from collect24 import jobs, models
from multi_data import Windows
from multi_train import Schedule


class Stage24(unittest.TestCase):
    def test_batch_plan(self):
        counts = Counter()
        names = set()
        routes = set()
        for job in jobs():
            self.assertIn(job['model'], models)
            town = job['town']
            primary = {e[0]:e for e in job['events'] if '_' not in e[0]}
            self.assertEqual(len(primary), 5)
            self.assertTrue(set(job['omit']) <= primary.keys())
            for event in job['events']:
                name, route, step, gap, *_, mode = event
                self.assertNotIn(name, names)
                names.add(name)
                routes.add((town,route))
                self.assertLess(99+gap,136)
                self.assertGreater(step*gap,8.)
                original, _, factor = name.partition('_')
                if factor == 'light':
                    self.assertEqual(event[:1]+event[1:4]+event[5:],
                                     [name]+primary[original][1:4]+primary[original][5:])
                    self.assertNotEqual(event[4],primary[original][4])
                elif factor:
                    self.assertEqual(event[1:-1],primary[original][1:-1])
                    self.assertEqual(factor,mode)
            counts[town] += len(job['events'])+len(job['omit'])
        self.assertEqual(counts,{f'Town{i:02}':75 for i in range(1,5)})
        self.assertEqual(len(routes),240)
        self.assertEqual(len(names),292)

    def test_one_use_in_regular_and_paired_windows(self):
        # Replace I/O only. Track the actual clip and frame passed to the model loader.
        clips=[dict(name=n,src=n,dst=n,signals=[None]*100) for n in ('a','a_left','b')]
        clips[1]['paired_with']='a'
        labels=[dict(labels=[]) for _ in range(100)]
        inputs=[]
        def observe(src,geometry,t,signals):
            inputs.append((Path(src).name,t))
            return (np.array([t]),)
        with (patch('multi_data.read',return_value=labels),
              patch('multi_data.supervision',return_value=()),
              patch('multi_data.model_input',side_effect=observe),
              patch('multi_data.np.load') as mock):
            mock.return_value.__enter__.return_value={'semantic':np.array([0])}
            data=Windows(clips)
            for epoch in (1,2,15,25):
                inputs.clear()
                order=Schedule(len(data))
                order.epoch=epoch
                for index in order:
                    paired,_,_=data[index]
                    if paired:
                        pair=inputs[-4:]
                        self.assertEqual([x[0] for x in pair],['a','a','a_left','a_left'])
                        self.assertEqual([x[1] for x in pair[:2]],[x[1] for x in pair[2:]])
                self.assertCountEqual(inputs,[(c['name'],t) for c in clips for t in range(100)])


if __name__=='__main__':
    unittest.main()
