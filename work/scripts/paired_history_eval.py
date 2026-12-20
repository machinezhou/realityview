"""Attribute each newly transferred pixel by age, source identity and geometric error."""
from collections import defaultdict

import numpy as np
from paired_common import OUT, N, digest, meta, save
from paired_assess import masks
from paired_history import ARMS
from paired_video import create


def evaluate():
    folders = {key:OUT/('mid_'+key) for key in ARMS}
    logs = {key:meta(path/'log.json')['frames'] for key,path in folders.items()}
    memory = {}
    results = {arm:[] for arm in ARMS}
    for t in range(N):
        memory.pop(t-11,None)
        with np.load(OUT/f'target_truth/{t:03d}.npz') as data:
            gt = {k:data['mid_'+k] for k in ['id','class','z']}
        reg = masks(gt)
        for label,path in folders.items():
            history = path/f'history/{t:03d}.npz'
            assert digest(history)==logs[label][t]['history']
            with np.load(history) as h:
                index,z,source,age = (h[k] for k in ['flat','z','idx','age'])
            ids = np.zeros_like(index)
            cls = np.zeros_like(index)
            for g in np.unique(age):
                m = age==g
                ids[m] = memory[t-int(g)][0][source[m]]
                cls[m] = memory[t-int(g)][1][source[m]]
            true_z = gt['z'].ravel()[index]
            matches = gt['id'].ravel()[index]==ids
            threshold = np.maximum(.20,true_z*.02)
            good = matches & (np.abs(z-true_z)<=threshold)
            far = (z>true_z+threshold)&~matches
            prev_car = (cls==14)|(cls==15)
            fg = (reg['truck']|reg['sedan']).ravel()[index]
            road = reg['road'].ravel()[index]
            values = dict(match=good,wrong_depth=(z<true_z-threshold),through=far,
                          missed=fg&far,car_target=fg,car_wrong=prev_car&~fg,
                          road_match=road&good,road=road,prior_car=prev_car)
            line = {key:int(v.sum()) for key,v in values.items()}
            line.update(t=t,added=len(index),ages=np.bincount(age,minlength=11).tolist(),
                        correct_by_age=np.bincount(age[good],minlength=11).tolist())
            results[label].append(line)
        with np.load(OUT/f'source_truth/{t:03d}.npz') as d:
            memory[t]=d['instance'].ravel(),d['category'].ravel()
    summary={}
    for label,rows in results.items():
        totals = {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in rows[0] if k!='t'}
        totals['supported'] = float(np.mean([r['supported'] for r in logs[label]]))
        summary[label] = totals
        print(label,{k:v for k,v in totals.items() if type(v)!=list})
    save(OUT/'history_stats.json',dict(summary=summary,rows=results))
    create('history_projection',[('mid_moving','当帧投影'),('mid_allpast','历史补洞  ·  保留运动点'),
             ('mid_static','历史补洞  ·  排除运动点'),('mid_withhold','排除运动点并保护疑似前景')])


if __name__=='__main__':
    evaluate()
