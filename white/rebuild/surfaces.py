"""Triangulate measured static surfaces in metres, without filling unsupported XY boxes."""
import numpy as np

SIDEWALK,TERRAIN,GROUND,BRIDGE,TRACK,WATER = 12,13,14,15,16,21
CODES = {'Sidewalks':SIDEWALK,'Terrain':TERRAIN,'Ground':GROUND,'Bridge':BRIDGE,
         'RailTrack':TRACK,'Water':WATER,'Roads':1}
TILE = 64
UNCLASSIFIED = 22


def landscape_samples(data):
    """A continuous measured surface can have depth with no known material class."""
    land = data['landscape']
    z = land['before']
    if not np.array_equal(z.shape,data['shape']):
        raise ValueError('Landscape survey grid')
    padded = np.pad(z,1,constant_values=np.nan)
    support = np.zeros(z.shape,'u1')
    for y,x in ((0,1),(1,0),(2,1),(1,2)):
        near = padded[y:y+z.shape[0],x:x+z.shape[1]]
        support += np.abs(near-z)<float(data['spacing'])*1.8
    keep = np.isfinite(z)&(support>=3)
    return z,keep


def levels(data):
    # Reject map-wide collision floors. Water collision planes often extend
    # below dry land. Their visible shoreline is unknown.
    tags = np.array([0]+[CODES.get(name,0) for name in data['labels']],'u1')
    hits = data['points']
    kind = tags[hits['kind']]
    keep = (kind!=0)&(kind!=WATER)&np.isfinite(hits['z'])
    roads = kind==1
    levels_cm = (hits['z'][roads]*100).round().astype('i4')
    level,count = np.unique(levels_cm,return_counts=True)
    floor = level[count>np.prod(data['shape'])*.5]
    if floor.size:
        keep[roads] &= ~np.isin(levels_cm,floor)
    h = hits[keep]
    kind = kind[keep]
    size = int(np.prod(data['shape']))
    if 'landscape' in data:
        z,valid = landscape_samples(data)
        # Geometry in the native survey takes precedence over anonymous colliders.
        valid.ravel()[h['cell']] = False
        cells = np.flatnonzero(valid)
        add = np.zeros(len(cells),dtype=h.dtype)
        add['cell'],add['z'] = cells,z.ravel()[cells]
        h = np.concatenate([h,add])
        kind = np.concatenate([kind,np.full(len(cells),UNCLASSIFIED,'u1')])
    for _ in range(2):
        height = np.full(size,-np.inf,'f4')
        np.maximum.at(height,h['cell'],h['z'])
        top = h['z']==height[h['cell']]
        code = np.zeros(size,'u1')
        np.maximum.at(code,h['cell'][top],kind[top])
        height[code==0] = np.nan
        yield height.reshape(data['shape']),code.reshape(data['shape'])
        below = h['z']<height[h['cell']]-2.
        h,kind = h[below],kind[below]


def tile_geometry(z,code,origin,step,layer):
    """Samples in the one-cell halo contribute to slopes and curb heights only."""
    active = code[1:-1,1:-1]>0
    if not active.any():
        return None
    y,x = np.where(active)
    center = z[y+1,x+1]
    tag = code[y+1,x+1]
    xy = np.column_stack((x,y))
    # A corner averages only same-class, locally connected samples.
    corners = np.array([[0,0],[1,0],[1,1],[0,1]])
    template = np.empty((len(x),4,4),'f4')
    template[:,:,:2] = (origin+(xy[:,None,:]+corners-.5)*step)*[1,-1]
    ids = 64000+layer*64+tag.astype('i4')
    template[:,:,3] = -(tag.astype('i4')*65536+ids)[:,None]
    for k,(dx,dy) in enumerate(corners):
        u = x[:,None]+dx+[0,1,0,1]
        v = y[:,None]+dy+[0,0,1,1]
        points = z[v,u]
        usable = (code[v,u]==tag[:,None])&(np.abs(points-center[:,None])<step*.9)
        template[:,k,2] = np.where(usable,points,0).sum(1)/usable.sum(1)
    # Same road ID as the lane mesh. Let the authored road and its markings
    # win depth ties with sampled pavement.
    template[tag==1,:,2] -= .025
    template[tag==1,:,3] = 0
    batches = [template[:,[0,1,2,0,2,3]]]
    for k,(dx,dy) in enumerate(((0,-1),(1,0),(0,1),(-1,0))):
        v,u = y+1+dy,x+1+dx
        low = z[v,u]
        edge = (tag==SIDEWALK)&(code[v,u]!=tag)&(center-low>.035)&(center-low<.35)
        if edge.any():
            wall = template[edge][:,[k,(k+1)%4,k,(k+1)%4,(k+1)%4,k]]
            wall[:,[2,4,5],2] = low[edge,None]
            # Two triangles with a common diagonal, top A,B and bottom a,b.
            batches.append(wall)
    return np.concatenate(batches).reshape(-1,4)


def surface_tiles(data):
    for layer,(z,c) in enumerate(levels(data)):
        ny,nx = z.shape
        z,c = np.pad(z,1,constant_values=np.nan),np.pad(c,1)
        step = float(data['spacing'])
        for y in range(0,ny,TILE):
            for x in range(0,nx,TILE):
                inds = np.s_[y:y+TILE+2,x:x+TILE+2]
                part = tile_geometry(z[inds],c[inds],data['origin']+np.array([x,y])*step,step,layer)
                if part is not None:
                    yield part
