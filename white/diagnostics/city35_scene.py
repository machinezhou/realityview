"""Two scripted, continuous urban display shots for frozen NeuralSRender playback."""
import os
from pathlib import Path

import numpy as np

from capture import ground, launch, out, xyz
from city34_scene import render
from collect24 import guard


class Street:
    source = Path(__file__).resolve()

    def path(self, world, fleet):
        m = world.get_map()
        path = []
        for i in range(201):
            poses = []
            for w,car in zip(self.waypoints(m,i/10),fleet,strict=True):
                tr = w.transform
                # Use level routes for the same 5-face rig as the previous display.
                assert abs((tr.rotation.pitch+180)%360-180)<.01
                tr.rotation.pitch = tr.rotation.roll = 0.
                h = ground(world,xyz(tr.location))
                if h is None:
                    heights = [ground(world,xyz(tr.location)+.6*np.array([dx,dy,0]))
                               for dx,dy in ((0,1),(0,-1),(1,0),(-1,0))]
                    valid = [v for v in heights if v is not None and abs(v-tr.location.z)<.25]
                    if len(valid)<2 or np.ptp(valid)>.08:
                        raise ValueError((i,str(tr),heights))
                    h = float(np.median(valid))
                tr.location.z = h-car["base"][2]
                poses.append(tr)
            xy = np.array([xyz(tr.location)[:2] for tr in poses])
            if i:
                assert np.linalg.norm(xy-prev,axis=1).max()<1.1
            prev = xy
            # Separating axis test using each car's oriented footprint.
            axes = np.array([[xyz(tr.get_forward_vector())[:2],xyz(tr.get_right_vector())[:2]]
                             for tr in poses])
            for a in range(len(poses)):
                for b in range(a):
                    dirs = np.concatenate([axes[a],axes[b]])
                    gap = np.abs(dirs@(xy[a]-xy[b]))
                    for k in (a,b):
                        gap -= np.abs(dirs@axes[k].T)@(np.array(fleet[k]["size"][:2])/2)
                    assert gap.max()>.35,(i,a,b,gap)
            path.append(poses)
        return path


class Avenue(Street):
    town = "Town03"
    vertical = True
    sun = (52.,135.,21.)
    colors = ["15,25,50","192,203,212","184,42,24","45,80,115",
              "222,224,218","48,63,77","204,174,93"]

    def waypoints(self,m,t):
        for lane,s in [(2,13+5.1*t),(2,32+4.95*t),(3,2+6.25*t),(3,39+4.75*t),
                       (-1,5+5.8*t),(-2,22+5.3*t),(-1,47+4.2*t)]:
            road,start = (29,34.) if lane>0 else (28,1.)
            origin = m.get_waypoint_xodr(road,lane,start)
            w, = [x for x in origin.next(s) if x.road_id in (28,29,1334,1335)]
            yield w

    def lights(self,i):
        return [[False]*3 for _ in self.colors]


class Turn(Street):
    town = "Town01"
    vertical = False
    sun = (35.,245.,34.)
    colors = ["15,25,50","180,54,26","199,211,220","55,77,121","198,194,179"]

    def waypoints(self,m,t):
        # Approach, coast through a right turn, then accelerate behind the lead vehicle.
        def ramp(u):
            return max(u,0)**2/6 - max(u-3,0)**2/6
        for u in (t,t+2.9):
            s = 7.4*u - 3.8*ramp(u-5.6) + 3.5*ramp(u-13.5)
            w, = [x for x in m.get_waypoint_xodr(12,-1,167.).next(1+s)
                  if x.road_id in (12,201,19)]
            yield w
        for r,s in ((12,195-7.1*t),(12,222-6.8*t),(19,105-4.8*t)):
            yield m.get_waypoint_xodr(r,1,s)

    def lights(self,i):
        return [[56<=j<86,False,45<=j<138] for j in (i,i+29)] + [[False]*3 for _ in range(3)]


if __name__=="__main__":
    shot = {"avenue":Avenue,"turn":Turn}[os.environ["RV_CITY35"]]()
    if os.getenv("CITY35_CHILD"):
        render(shot)
    else:
        guard(25_000_000_000)
        os.environ["CITY35_CHILD"] = "1"
        launch(out,shot.source,25_000_000_000)
