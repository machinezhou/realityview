"""Report the actual lane, position and masks of each staged slow pass after capture."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from collect24 import read, write, digest


def audit(root,out):
    import carla as c
    receipt = read(root/'receipt.json')
    assert digest(root/'plan.json')==receipt['plan']
    lookup,report = {},{}
    sheet = Image.new('RGB',(6*256,7*164))
    draw = ImageDraw.Draw(sheet)
    for j,name in enumerate(sorted(receipt['complete'])):
        dst = root/'pairs'/name
        src = Path(read(dst/'manifest.json')['source'])
        event = read(src.parent/'plan.json')
        town = event['town']
        if town not in lookup:
            path = Path('upstream/carla-0.9.15/CarlaUE4/Content/Carla/Maps/OpenDrive')/(town+'.xodr')
            lookup[town] = c.Map(town,path.read_text())
        route,counts = [],np.zeros((2,5),np.int64)
        for t in range(100):
            path = f'{t:03}'
            sr = read(dst/'input'/(path+'.json'))
            x,y,z = np.array(sr['ego'])[:3,3]
            w = lookup[town].get_waypoint(c.Location(x,-y,z),False) if event['surface']=='Roads' else None
            route.append(dict(t=t,xy=[x,-y],lane=[w.road_id,w.lane_id,w.s] if w else None))
            with np.load(dst/(path+'.npz')) as gt,np.load(dst/'input'/(path+'.npz')) as geo:
                label = gt['target']
                instance = geo['instance']
            for i,a in enumerate(sr['actors'][1:]):
                u,v,_ = a['bottom']
                mask,body = label==i+2,instance==i+2
                area = mask.sum()
                angle = abs(np.degrees(np.arctan2(v,u)))
                overlap = (mask&body).sum()
                counts[i] += [area,body.sum(),overlap,int(70<=angle<=100 and area>500),
                              int(area>500 and 2*overlap<=area)]
        report[name] = dict(town=town,event=event,counts=counts.tolist(),route=route,
                            audit=digest(dst/'audit.json'))
        x0,y0 = (j%6)*256,(j//6)*164
        frame = Image.fromarray(np.load(src/'030_gt.npy')).resize((256,144))
        sheet.paste(frame,(x0,y0))
        draw.text((x0+4,y0+145),name,fill='white')
    sheet.save(out/'survey.jpg',quality=94)
    write(out/'routes.json',dict(receipt=digest(root/'receipt.json'),source=digest(Path(__file__)),
          counts=['visible','proxy','intersection','side_instances','low_overlap'],data=report))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    audit(args.root,args.out)
