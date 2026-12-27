"""Balance feasible relative headings and longitudinal ranges without changing the rig."""
import numpy as np


def arrange(layout,length,sign,paths):
    u=np.linspace(0.,1.,100)
    kind=layout['type']
    if kind=='cross':
        # The leading vehicle enters the lane while ego approaches. All motion follows
        # its longitudinal axis. End clearance is checked with oriented footprints.
        angle=layout['yaw']
        d=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        paths[:,1,:2]=[length+layout.get('end_gap',6.2),0.]+(u[:,None]-1.)*4.5*d
        paths[:,1,2]=angle
        paths[:,2,0]=length*u+.35
        paths[:,2,1]=3.45*sign
        paths[:,2,2]=0.
    elif kind=='follow':
        paths[:,1,0]=length*u+8.15+1.95*np.cos(np.pi*u)
    elif kind=='distant':
        # Separate the two projected silhouettes. Measure the actual distance in
        # every frame, so entering a closer band is recorded without duplicating it.
        for i,(lane,yaw) in enumerate(layout['cells'],1):
            paths[:,i,0]=length*.68+22.15+7.65*(i-1)
            paths[:,i,1]=lane*3.45
            paths[:,i,2]=yaw
    elif kind=='park':
        for i,yaw in enumerate(layout['yaws'],1):
            paths[:,i,2]=yaw
            paths[:,i,1]=sign*(3.5 if yaw%180==0 else 4.72)
    else:
        raise ValueError(layout)
    return paths
