"""Untextured, bottom-centred meshes. Only SR dimensions and category select shape."""
from functools import lru_cache
import numpy as np

from geometry import sedan
from scenery import BOX, bar, crown

PEDESTRIAN, BIKE, MOTORBIKE, RIDER = 17,18,19,20


def wheel(x,y,z,r,width):
    angles = np.arange(17)*np.pi/8
    ring = np.column_stack((r*np.cos(angles),np.zeros(17),r*np.sin(angles)))
    a,b = [ring+[x,y+dy,z] for dy in (-width/2,width/2)]
    return np.concatenate([np.stack([a[:-1],a[1:],b[1:],a[:-1],b[1:],b[:-1]],1).reshape(-1,3),
                           *[np.stack([v[:-1],v[1:],np.tile(v[:-1].mean(0),(16,1))],1).reshape(-1,3)
                             for v in (a,b)]])


def human(seated):
    pelvis = np.array([-.08,0,.46] if seated else [0.,0.,.47])
    shoulder = np.array([.03,0.,.79] if seated else [0.,0.,.78])
    parts = [bar(pelvis,shoulder,.102),crown(shoulder+[.015,0,.11],np.array([.072,.067,.10]))]
    for sign in (-1,1):
        hip = pelvis+[0,.059*sign,0]
        knee = np.array([.15 if seated else 0,.075*sign,.29 if seated else .235])
        foot = np.array([.05 if seated else 0,.085*sign,.14 if seated else .03])
        top = shoulder+[0,.122*sign,-.025]
        elbow = top+[.02 if seated else -.02,.025*sign,-.16]
        hand = elbow+[.17 if seated else .055,0,.035 if seated else -.145]
        parts.extend([bar(hip,knee,.052),bar(knee,foot,.039),foot+[.032,0,0]+BOX*[.073,.04,.03],
                      bar(top,elbow,.035),bar(elbow,hand,.027)])
    return np.vstack(parts)


def cycle(motor, rider):
    parts = [wheel(x,0,.18,.18,.105 if motor else .034) for x in (-.32,.32)]
    pts = np.array([[-.32,0,.18],[-.02,0,.14],[-.1,0,.49],[.22,0,.44],[.32,0,.18],[.19,0,.57]])
    parts += [bar(pts[i],pts[j],.024 if motor else .013)
              for i,j in ((0,1),(0,2),(1,2),(1,3),(2,3),(4,5))]
    parts += [pts[2]+BOX*[.076,.055,.02],pts[5]+BOX*[.022,.16,.015]]
    if motor:
        parts.append(BOX*[.2,.09,.113]+[.01,0,.325])
    if rider:
        parts.append(human(True)+[0,0,.05])
    return np.vstack(parts)


def commercial(kind, size):
    length,width,height = size
    lower = .20 if kind=='truck' else .14
    parts = []
    def box(x0,x1,y,z0,z1):
        parts.append((BOX*[(x1-x0)/2,y,(z1-z0)/2]+[(x1+x0)/2,0,(z1+z0)/2])*size)
    box(-.48,.48,.47,lower,.35)
    if kind=='truck':
        box(-.5,.19,.5,.27,1)
        box(.22,.5,.465,.24,.82)
    elif kind=='pickup':
        box(-.5,.5,.49,.2,.55)
        box(-.12,.31,.45,.55,1)
        box(-.49,-.45,.47,.55,.64)
    else:
        box(-.5,.5,.495,.2,1)
    radius = min(.22*height,.095*length,.55)
    for x in (-.333,.33):
        for sign in (-1,1):
            parts.append(wheel(x*length,.428*sign*width,radius,radius,width*.135))
    return np.vstack(parts)


def body_class(actor):
    kind = actor['category'].lower()
    if kind=='sedan':
        length,width,height = actor['size']
        if height>1.65 and length<5.6:
            return 'suv'
        if length<4.35 and height<1.44:
            return 'coupe'
    return kind


@lru_cache(maxsize=128)
def actor_mesh(kind,size):
    if len(size)!=3 or not np.isfinite(size).all() or min(size)<=0:
        raise ValueError(size)
    if kind in ('car','sedan','coupe','suv','hatchback'):
        vertices = sedan(size)
        p = vertices[:,:3]
        if kind in ('suv','hatchback','coupe'):
            # Keep wheelbase, bottom and lamp zones fixed. Alter only the roof profile.
            top = np.clip((p[:,2]/size[2]-.54)/.28,0,1)
            shift = {'coupe':.045,'suv':-.115,'hatchback':-.135}[kind]
            p[:,0] += shift*size[0]*top*np.clip(.55-2*p[:,0]/size[0],0,1)
            p[:,0] = np.clip(p[:,0],-size[0]/2,size[0]/2)
        return vertices,2
    if kind in ('bus','truck','van','pickup'):
        xyz,tag = commercial(kind,size),2
    elif kind in ('pedestrian','person'):
        xyz,tag = human(False),PEDESTRIAN
    elif kind in ('bike','bicycle','motorcycle','rider','motorcycle_rider'):
        motor = kind.startswith('motorcycle')
        seated = kind.endswith('rider')
        xyz,tag = cycle(motor,seated),RIDER if seated else (MOTORBIKE if motor else BIKE)
    else:
        raise ValueError('Unsupported SR category '+kind)
    xyz = ((xyz-xyz.min(0))/np.ptp(xyz,axis=0)-[.5,.5,0])*size
    # Uncalibrated lamp locations stay unknown.
    return np.column_stack([xyz,np.zeros(len(xyz))]).astype('f4'),tag
