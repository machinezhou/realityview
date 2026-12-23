"""Town02 cooked UE4.26 LOD0. Only local XYZ polygons, no appearance, enter SR."""
import hashlib,json,re,struct
from pathlib import Path
import numpy as np
from PIL import Image

STATIC=Path('upstream/carla-0.9.15/CarlaUE4/Content/Carla/Static')

def clip(poly,col,bound,sign):
    result=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        inside=(a[col]-bound)*sign>=0
        if inside: result.append(a)
        if inside!=((b[col]-bound)*sign>=0):
            result.append(a+(b-a)*((bound-a[col])/(b[col]-a[col])))
    return result

def read_mesh(p,limits):
    data=p.read_bytes()
    # UE cooked PositionVertexBuffer stride, count, serialized bulk stride, count.
    matches=[]
    for i in range(len(data)-16):
        a,n,b,m=struct.unpack_from('<4I',data,i)
        if a==b==12 and n==m and 3<=n<500: matches.append((i,n))
    (i,n),=matches
    pos=np.frombuffer(data,'<f4',3*n,i+16).reshape(n,3)/100.
    j=i+16+12*n
    assert struct.unpack_from('<4I',data,j+2)==(2,n,0,0)
    assert struct.unpack_from('<II',data,j+18)==(8,n)
    j+=26+8*n
    assert struct.unpack_from('<II',data,j)==(4,2*n)
    uv=np.frombuffer(data,'<f2',4*n,j+8).reshape(n,4)[:,:2]
    vertices=np.column_stack((pos,uv)).astype(float)
    j+=8+8*n
    assert struct.unpack_from('<4I',data,j+2)==(4,n,4,n)
    j+=18+4*n
    wide,unit,size=struct.unpack_from('<3I',data,j)
    assert not wide and unit==1 and size%6==0
    indices=np.frombuffer(data,'<u2',size//2,j+12).reshape(-1,3)
    assert indices.max()<n
    faces=[]
    for tri in vertices[indices]:
        poly=list(tri)
        for axis,(lo,hi) in enumerate(limits,3):
            poly=clip(clip(poly,axis,lo,1),axis,hi,-1)
        for k in range(1,len(poly)-1):
            faces.extend([q[:3] for q in (poly[0],poly[k],poly[k+1])])
    return np.ptp(pos,0)/2,(pos.min(0)+pos.max(0))/2,np.array(faces)

def extract(objects,folder):
    # Recover nominal bounds of painted band from alpha, ignoring small wear holes.
    tex=STATIC/'GenericMaterials/LaneMarking/T_LaneMarking_Broken_d.ubulk'
    block=tex.read_bytes()
    assert len(block)==1392640
    alpha=np.asarray(Image.frombytes('RGBA',(1024,1024),block[:1024**2],'bcn',3))[:,:,3]
    limits=[]
    for axis in (0,1):
        mass=(alpha>=128).sum(axis)
        support=np.flatnonzero(mass>mass.max()*.5)
        limits.append([support.min()/1024,(support.max()+1)/1024])
    paths=sorted((STATIC/'RoadLine').glob('St_Road_*[Mm]arking*.uexp'))
    assert len(paths)==3
    meshes=[read_mesh(p,limits) for p in paths]
    result=[]
    for name,mat,bbox in objects:
        assert name.startswith('Road_Marking_Town02_')
        center,ext=[np.array(re.findall(r'[xyz]=(-?[.0-9]+)',part),float)
                    for part in bbox.split('Rotation')[0].split('Extent')]
        _,mid,tri,=next(x for x in meshes if np.allclose(x[0],ext,atol=.0001))
        transform=np.array(mat)
        np.testing.assert_allclose(transform[:3,:3]@mid+transform[:3,3],center,atol=.001)
        result.append(tri@transform[:3,:3].T+transform[:3,3])
    assert len(result)==90
    raw=np.vstack(result)
    with (folder/'markings.json').open('x') as f:
        json.dump(dict(xyz=raw.tolist(),uv_bounds=limits,count=len(objects),
            sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[tex]}),f)
