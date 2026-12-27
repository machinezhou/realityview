"""Measure usable car observations by intersecting *matching* IDs after rendering.

Target masks only enter the evaluator. This does not measure fish-eye visibility.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path

import numpy as np

from rebuild.replay import CONFIG_SHA, checked, clips, digest, require
from rebuild.scene import SurveyClip, survey_reader


def compare(ids, mask, count):
    # A static map prop is neither background truth nor a scripted car.
    valid = ids <= count
    predicted = np.bincount(ids[valid].ravel(), minlength=count + 1)
    target = np.bincount(mask.ravel(), minlength=count + 1)
    common = np.bincount(mask[ids == mask].ravel(), minlength=count + 1)
    return np.stack([target[1:count+1], predicted[1:], common[1:count+1]], axis=-1)


def evaluate(clip, t, ids, label):
    with np.load(io.BytesIO(checked(clip.root/f'{t:03}.npz', label['mask']))) as f:
        return observations(clip, t, ids, f['target'], label)


def observations(clip, t, ids, mask, label):
    actors = json.loads(checked(clip.path(t).with_suffix('.json'), clip.inputs[t]['sr_sha']))['actors']
    metrics = compare(ids, mask, len(actors))
    require(list(metrics[:, 0]) == label['pixels'][:len(actors)], 'target alignment')
    rows = []
    for k, (actor, (gt, drawn, both)) in enumerate(zip(actors, metrics, strict=True)):
        x, y, _ = actor['bottom']
        r = actor['rotation']
        rows.append([t, k + 1, x, y, np.degrees(np.arctan2(r[1][0], r[0][0])), gt, drawn, both])
    return rows


def summarize(items):
    gt, pred, common = items[:, 5:].T
    iou = common / np.maximum(1, gt + pred - common)
    return dict(observations=len(items), common_pixels=int(common.sum()),
                visible=int((gt > 500).sum()), aligned=int(((common > 500) & (iou >= .5)).sum()),
                iou=float(common.sum()/max(1, (gt + pred - common).sum())))


def main(out, reference):
    meta = json.loads((reference/'metrics.json').read_bytes())
    require(not meta['sample'] and meta['config'] == CONFIG_SHA, 'reference')
    classes = json.loads(checked(reference/'rt2.json', meta['rt2']))
    reader = survey_reader(Path(meta['assets']))
    cfg = clips()
    records = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for index, spec in sorted(enumerate(cfg), key=lambda item: (item[1]['map'], item[1]['name'])):
            if spec['split'] != 'train':
                continue
            clip = SurveyClip(spec)
            labels = json.loads(checked(clip.root/'supervision.json', spec['labels']))
            queue = deque()
            for t in range(100):
                z, _, c, ids, _, _ = reader.read(clip, t)
                require(digest(c.tobytes()) == classes[spec['name']][t], 'different render')
                queue.append(pool.submit(evaluate, clip, t, ids, labels[t]))
                if len(queue) > 9:
                    records.extend([[index, *row] for row in queue.popleft().result()])
            while queue:
                records.extend([[index, *row] for row in queue.popleft().result()])
    reader.close()
    publish(out, meta, cfg, records)


def publish(out, meta, cfg, records):
    data = np.array(records)
    car = data[:, 1:]
    ego = car[:, 1] == 1
    near = np.hypot(car[:, 2], car[:, 3]) < 8
    side = np.array([Path(cfg[int(i)]['dst']).parent == Path('runs/sideCap01/pairs') for i in data[:, 0]])
    summary = dict(ego=summarize(car[ego]), others=summarize(car[~ego]),
                   near=summarize(car[~ego & near]), side_near=summarize(car[~ego & near & side]),
                   baseline_near=summarize(car[~ego & near & ~side]))
    require(summary['ego']['observations'] == 44000 and summary['others']['observations'] == 43500,
            'wrong denominator')
    with (out/'observations.npy').open('xb') as f:
        np.save(f, data, allow_pickle=False)
    report = dict(config=CONFIG_SHA, reference=meta['rt2'], summary=summary,
                  columns=['clip', 'frame', 'actor', 'x', 'y', 'yaw', 'gt', 'drawn', 'common'],
                  data=digest((out/'observations.npy').read_bytes()), code=digest(Path(__file__).read_bytes()))
    with (out/'observations.json').open('x') as f:
        json.dump(report, f, indent=2)
    print('PASS', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    main(args.out, args.reference)
