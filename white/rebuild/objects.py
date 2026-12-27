"""Static geometry in CARLA world coordinates. Appearance and camera labels are absent."""
from collections import defaultdict
import re

import numpy as np

from scenery import BASE, BOX, bar, crown, shape
from rebuild.actors import actor_mesh
from rebuild.replay import require


def roadside(o, sections):
    """Build a measured barrier section and keep gaps between disjoint rails."""
    c,h,r = (np.array(o[k]) for k in ('center','half','rotation'))
    axis = int(h[1]>h[0])
    u,v,w = r[:,axis],r[:,1-axis],r[:,2]
    length,thickness,height = h[axis],h[1-axis],h[2]
    if thickness>1.5:
        # An aggregate curve has no reliable long axis.
        return None
    if o['form']=='rail' and length<.65 and thickness>.27:
        return crown(c,h)
    if o['form']=='rail' and thickness<.21 and .3<height<.5:
        # Corrugated steel beam. The collision hull slopes down between
        # posts and therefore cannot describe the open lower part.
        sides = np.array([.0,.26,.52,.78,1.])
        parts = []
        for y in (-1,1):
            surface = (c+w*height*(.05+.88*sides[:,None])+
                       y*v*thickness*np.array([.76,1,.72,1,.76])[:,None])
            a,b = surface-u*length,surface+u*length
            parts.append(np.stack([a[:-1],b[:-1],b[1:],a[:-1],b[1:],a[1:]],1).reshape(-1,3))
        parts.append(bar(c-u*length+w*.94*height,c+u*length+w*.94*height,thickness*.48))
        n = max(1,round(length*2/1.65))
        for t in np.arange(n)*2/n-1:
            p = c+u*length*t
            parts.append(bar(p-w*height,p+w*height,min(.065,thickness)))
        return np.vstack(parts)
    profile = sections.get(o['source'])
    if profile is None:
        return shape(o)
    keep = np.isfinite(profile).sum(1)>=3
    if not keep.any():
        return shape(o)
    resolution = len(keep)
    pieces = []
    bounds = np.flatnonzero(np.diff(np.r_[False,keep,False]))
    for first,last in bounds.reshape(-1,2):
        # Collision bodies sometimes span open wire panels. Above the solid
        # base of a tall noise barrier use posts and rails, not a filled box.
        if o['form']=='rail' and height>1. and keep.mean()>.85:
            last = min(last,round(resolution*.59/height))
        if last<=first:
            continue
        levels = np.arange(first,last)
        depth = np.nanmedian(profile[levels],axis=1)
        z = (np.arange(first,last+1)*2/resolution-1)*height
        wide = np.clip(np.abs(np.interp(z,(z[1:]+z[:-1])/2,depth)),.012,thickness)
        # Extrude each change in cross section. Ends are capped.
        centers = c+z[:,None]*w
        rings = np.array([centers+u*a*length+v*b*wide[:,None]
                          for a,b in ((1,1),(-1,1),(-1,-1),(1,-1))])
        other = np.roll(rings,1,axis=0)
        pieces.append(np.stack([rings[:,:-1],rings[:,1:],other[:,1:],
                                rings[:,:-1],other[:,1:],other[:,:-1]],2).reshape(-1,3))
        pieces += [rings[[0,1,2,0,2,3],i] for i in (0,-1)]
    if not keep.all() or (height>1. and o['form']=='rail'):
        radius = min(thickness,.048)
        for sign in (-1,1):
            p = c+u*sign*(length-radius)
            pieces.append(bar(p-w*height,p+w*height,radius))
        if o['form']=='rail' and height>1.:
            pieces.append(bar(c-length*u+height*w,c+length*u+height*w,.034))
    return np.vstack(pieces) if pieces else None


def conifer(half):
    """Use a tapered evergreen profile. Box corners contain mostly empty air."""
    angle = np.arange(13) * np.pi / 6
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    # Heights and radii are approximate fractions of the measured half extents.
    rings = [half * np.column_stack([unit * radius, np.full(len(angle), height)])
             for height, radius in ((-.62, .05), (-.54, .81), (-.2, .72), (.2, .55),
                                    (.60, .33), (1., .01))]
    return np.vstack([np.stack([a[:-1], a[1:], b[1:], a[:-1], b[1:], b[:-1]], 1).reshape(-1, 3)
                      for a, b in zip(rings, rings[1:])])


def palm(half):
    """Open fronds at the top of a palm. No solid hull between individual leaves."""
    parts = []
    for layer in range(2):
        for i in range(10):
            angle = (i + layer * .5) * np.pi / 5
            axis = np.array([np.cos(angle), np.sin(angle), 0.])
            across = np.array([-axis[1], axis[0], 0.])
            distance = np.array([0., .24, .54, .96]) * (1. - .32 * layer)
            height = [.55, .78, .74, .32] if layer == 0 else [.55, .86, .99, .84]
            spine = distance[:,None] * axis
            spine[:,2] = height
            span = np.array([.012, .037, .084, .003])[:,None] * across
            a,b = (spine - span) * half, (spine + span) * half
            parts.append(np.stack([a[:-1],a[1:],b[1:],a[:-1],b[1:],b[:-1]],1).reshape(-1,3))
    return np.vstack(parts)


def vegetation(o, name):
    c,h,r,base = (np.asarray(o[k]) for k in ('center','half','rotation','anchor'))
    # Terrain and distant backdrop cards also have Vegetation labels.
    if max(h)>25 or re.search('background|big_plane|terrain',name,re.I):
        return None
    if 'stone' in name.lower():
        return c+crown(np.zeros(3),h)@r.T
    if min(h)<.012:
        return c+(BOX*np.maximum(h,.001))@r.T
    if o['form']=='bush':
        return c+crown(np.zeros(3),h)@r.T
    # Preserve the measured orientation. The canopy is narrower near its tip
    # and does not fill the gap between ground and lower branches.
    trunk = min(.36,min(h[:2])*.052)
    bot = c-r[:,2]*h[2]
    if np.linalg.norm(base-bot)>.45*h[2]:
        base = bot
    if 'palm' in name.lower():
        return np.vstack([bar(base,c+.55*h[2]*r[:,2],trunk),c+palm(h)@r.T])
    if re.search('pine|spruce|conifer',name,re.I):
        canopy = conifer(h)
    else:
        canopy = crown(np.array([0.,0.,h[2]*.20]),h*[.92,.92,.80])
    return np.vstack([bar(base,c+.1*h[2]*r[:,2],trunk),c+canopy@r.T])


def footprint(data,label):
    height = np.full(int(np.prod(data['shape'])),-np.inf,'f4')
    pts = data['points']
    pts = pts[pts['kind']==list(data['labels']).index(label)+1]
    np.maximum.at(height,pts['cell'],pts['z'])
    return height.reshape(data['shape']),data['origin'],float(data['spacing'])


def extrusion(o, scan, building=False):
    # Detailed intersections of the measured footprint with each object's own
    # vertical envelope. No new facade is extended below its known bottom.
    c,h,r = (np.asarray(o[k]) for k in ('center','half','rotation'))
    grid,origin,step = scan
    if building and (min(h)<.75 or abs(r[2,2])<.99):
        return shape(o)
    extent = np.abs(r)@h
    a,b = [np.clip(np.floor((c[:2]+s*extent[:2]-origin)/step).astype(int)+i,
                   0,grid.shape[::-1]) for s,i in ((-1,0),(1,2))]
    x0,y0 = a
    x1,y1 = b
    z = grid[y0:y1,x0:x1]
    y,x = np.mgrid[y0:y1,x0:x1]
    xy = np.stack([x,y],axis=-1)*step+origin
    mask = (np.abs((xy-c[:2])@r[:2,:2])<=h[:2]+.02).all(-1)
    low = c[2]-h[2]
    ok = mask & (z>low+.2)&(z<=c[2]+h[2]+.35)
    if building and ok.sum()<max(8,mask.sum()*.20):
        return shape(o)
    if not ok.any():
        return None
    yy,xx = np.where(ok)
    top = z[ok]
    coords = xy[ok]
    verts = np.empty((len(top),4,3))
    verts[:,:,:2] = coords[:,None]+step*np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.5
    verts[:,:,2] = top[:,None]
    parts = [verts[:,[0,1,2,0,2,3]]]
    heights = np.pad(np.where(ok,z,low),1,constant_values=low)
    for k,(dx,dy) in enumerate(((0,-1),(1,0),(0,1),(-1,0))):
        neighbor = heights[yy+1+dy,xx+1+dx]
        edge = top>neighbor+.001
        other = (k+1)%4
        side = verts[edge][:,[k,other,k,other,other,k]]
        side[:,[2,4,5],2] = neighbor[edge,None]
        parts.append(side)
    return np.concatenate(parts).reshape(-1,3)


def parked(obj):
    # A stationary map prop carries no signal state. The app supplies disabled
    # prop IDs separately when a synthetic actor replaces a parked prop.
    h = np.abs(obj['half'])
    rot = np.array(obj['axes'])[:3,:3]
    if h[1]>h[0]:
        h = h[[1,0,2]]
        rot = rot[:,[1,0,2]]*[1,-1,1]
    if not (1.<h[0]<9 and .45<h[1]<1.8 and .4<h[2]<2.8):
        return None
    kind = 'van' if obj['label']=='Truck' else ('hatchback' if h[0]<2 else 'car')
    v,_ = actor_mesh(kind,tuple(2*h))
    return obj['center']+(v[:,:3]*[1,-1,1]-[0,0,h[2]])@rot.T


def object_tiles(clip,data,sections,hidden,counts):
    legacy = clip.resource('static')['elements']
    inventory = {o['id']:o for o in clip.resource('inventory')['objects']}
    objects = list(legacy)
    existing = {o['source'] for o in legacy}
    codes = {'Vegetation':7,'TrafficSigns':6,'Fences':9,'Walls':8,'GuardRail':10,
             'Car':2,'Truck':2,'Bridge':15}
    for key,obj in sorted(inventory.items()):
        if key in existing or key in hidden or obj['label'] not in codes:
            continue
        sem = codes[obj['label']]
        h = np.abs(obj['half'])
        if np.count_nonzero(h>.001)<2:
            counts['degenerate'] += 1
            continue
        mode = {7:'bush',9:'fence',10:'rail'}.get(sem,'box')
        objects.append(dict(semantic=sem,instance=BASE+len(objects),source=key,
                            center=obj['center'],half=np.maximum(h,.001),
                            rotation=np.array(obj['axes'])[:3,:3],
                            anchor=np.array(obj['pose'])[:3,3],form=mode))
    require(BASE+len(objects)<64000,'static ID overflow')
    groups = defaultdict(list)
    scans = {label:footprint(data,label) for label in ('Buildings','Walls','GuardRail','Fences','Bridge')}
    for o in objects:
        obj = inventory[o['source']]
        tag = o['semantic']
        if tag==2:
            xyz = parked(obj)
        elif tag==15:
            # Elevated deck boxes can include the entire opening below.
            # Reconstruct only measured parapets and well-defined beams.
            if 'beam' in obj['name'].lower() and min(o['half'][:2])<1.:
                xyz = shape(o)
            elif o['half'][2]<1.5:
                xyz = extrusion(o,scans['Bridge'])
            else:
                xyz = None
        elif tag==7:
            xyz = vegetation(o,obj['name'])
        elif tag in (8,9,10) and min(o['half'][:2])>1.5:
            xyz = extrusion(o,scans[obj['label']])
        elif tag in (9,10):
            xyz = roadside(o,sections)
        elif tag==3:
            xyz = extrusion(o,scans['Buildings'],True)
        else:
            xyz = shape(o)
        if xyz is None:
            counts['unsupported_'+obj['label']] += 1
            continue
        counts['used_'+obj['label']] += 1
        code = -(tag*65536+o['instance'])
        vertices = np.column_stack([xyz*[1,-1,1],np.full(len(xyz),code)]).astype('f4')
        groups[tuple(np.floor(np.asarray(o['center'])[:2]/22))].append(vertices)
    for key in sorted(groups):
        yield np.vstack(groups[key])
