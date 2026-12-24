"""Convert simulator map objects to a geometry-only static SR layer."""
import json,re
from pathlib import Path
import numpy as np

NAMES=['unknown','road','vehicle','building','streetlamp','signal','sign',
       'vegetation','wall','fence','guardrail','pole']
PALETTE=np.array([[12,18,28],[85,98,110],[238,241,242],[139,147,176],
                  [255,204,79],[253,122,132],[110,196,255],[72,141,111],
                  [178,147,120],[165,184,176],[106,185,183],[202,190,145]],np.uint8)
CODES=dict(Buildings=3,Poles=11,TrafficLight=5,TrafficSigns=6,Vegetation=7,
           Walls=8,Fences=9,GuardRail=10)
BASE=1024

def compile_map(inventory):
    assert inventory['map'].split('/')[-1] in ('Town01','Town02','Town03','Town04','Town05') and inventory['version'].startswith('0.9.15')
    elements=[]
    seen=set()
    for o in sorted(inventory['objects'],key=lambda o:o['id']):
        sem=CODES.get(o['label'])
        if not sem:continue
        c=np.array(o['center'])
        h=np.abs(o['half'])
        rot=np.array(o['axes'])[:3,:3]
        anchor=np.array(o['pose'])[:3,3]
        form='box'
        if sem==11 and re.search('lamp|parklight|streetlight|highwaylight',o['name'],re.I):
            if h[2]<1:continue  # separate overlapping emissive housing components
            sem=4
            form='arm' if h[0]>1.5 else 'double'
        elif sem==7:
            if 'stone' in o['name'].lower(): continue
            form='tree' if h[2]>2 else 'bush'
        elif sem==9:form='fence'
        elif sem==10:form='rail'
        elif sem==11:form='post'
        if h.min()<.005:continue
        key=(sem,*np.round(np.r_[c,h,rot.ravel()],3))
        if key in seen:continue
        seen.add(key)
        elements.append(dict(instance=BASE+len(elements),source=o['id'],semantic=sem,
                             center=c.tolist(),half=h.tolist(),rotation=rot.tolist(),
                             anchor=anchor.tolist(),form=form))
    assert len(elements)+BASE<2**16
    return dict(map=inventory['map'].split('/')[-1],version='static-v2',coordinates='CARLA world metres',
                semantics=NAMES,elements=elements)

def cube():
    p=np.array([[x,y,z] for z in (-1,1) for y in (-1,1) for x in (-1,1)])
    q=np.array([[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]])
    return p[q[:,[0,1,2,0,2,3]].ravel()]

BOX=cube()

def bar(a,b,radius):
    v=b-a
    n=v/np.linalg.norm(v)
    u=np.cross(n,[1,0,0] if abs(n[0])<.9 else [0,1,0])
    u*=radius/np.linalg.norm(u)
    return (a+b)/2+BOX@np.array([u,np.cross(n,u),v/2])

def crown(center,half):
    theta=np.arange(9)*np.pi/4
    pts=np.c_[np.cos(theta),np.sin(theta)]
    rings=[center+half*np.c_[pts*w,np.full(9,z)] for z,w in
           [(-1,.2),(-.5,.87),(.25,1),(.78,.57),(1,.08)]]
    return np.vstack([np.stack([a[:-1],a[1:],b[1:],a[:-1],b[1:],b[:-1]],1).reshape(-1,3)
                      for a,b in zip(rings,rings[1:])])

def shape(o):
    c,h,r,base=map(lambda k:np.array(o[k]),('center','half','rotation','anchor'))
    mode=o['form']
    up=np.array([0.,0.,1.])
    if mode in ('arm','double'):
        height=h[2]*2
        if mode=='arm':
            a=base+up*height*.82
            b=base+(c-base)*2
            b[2]=base[2]+height-.2
            mid=(a+b)/2+up*.37
            return np.vstack([bar(base,a,.085),bar(a,mid,.055),bar(mid,b,.055),
                              b+(BOX*[.32,.16,.1])@r.T,base+up*.32+BOX*[.16,.16,.32]])
        a=base+up*height*.84
        parts=[bar(base,a,.064)]
        for sign in (-1,1):
            b=a+r[:,0]*sign*h[0]*.75
            parts.extend([bar(a,b,.042),bar(b,b-up*.4,.038),b-up*.4+BOX*[.16,.16,.11]])
        return np.vstack(parts)
    if mode=='post' and h[2]>2:
        return bar(c-up*h[2],c+up*h[2],min(.11,h[0]))
    if mode=='tree':
        trunk=bar(base,base+up*h[2],min(.37,h[0]*.055))
        return np.vstack([trunk,crown(c+up*h[2]*.28,h*[.80,.80,.72])])
    if mode=='bush':return crown(c,h)
    if mode=='fence':
        # The posts span the full panel. Bound the top and bottom rails inside
        # the panel and leave the opening transparent, without an opaque slab.
        axis=int(h[1]>h[0])
        radius=min(h[1-axis],.04)
        d=r[:,axis]*(h[axis]-radius)
        dz=r[:,2]*(h[2]-radius)
        return np.vstack([bar(c-d+v,c+d+v,radius*.65) for v in (-dz,dz)]
                         +[bar(c+b-dz,c+b+dz,radius) for b in (-d,d)])
    if mode=='rail':
        axis=int(h[1]>h[0])
        d=r[:,axis]*h[axis]
        return np.vstack([bar(c-d+up*z*h[2],c+d+up*z*h[2],.055) for z in (.7,-.2)]
                         +[bar(c+d-up*h[2],c+d+up*h[2],.06)])
    return c+(BOX*h)@r.T

def mesh(layer):
    batches=[]
    for o in layer['elements']:
        xyz=shape(o)*[1,-1,1]
        # Negative packed tags disjoint from road and lamp attributes, exact in fp32.
        tag=-(o['semantic']*65536+o['instance'])
        batches.append(np.column_stack((xyz,np.full(len(xyz),tag))))
    v=np.vstack(batches).astype('f4')
    assert np.isfinite(v).all()
    return v
