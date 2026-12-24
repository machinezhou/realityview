"""Pure geometry only. No image or label loaders."""
import json, struct
from pathlib import Path
import numpy as np
import moderngl as gl
from scenery import mesh

ASSET = Path('data/models/dr_mesh/sedan.glb')
W,H = 1280,720
F = W/2/np.tan(np.radians(55))
# CARLA local (forward,right,up) -> ego (forward,left,up) -> camera (right,down,forward).
FLIP = np.diag([1,-1,1,1])
OPT = np.array([[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]])

def sedan(size):
    # Executive Sedan, vinish.dev, CC BY 4.0. Only surface geometry and lamp groups.
    with ASSET.open('rb') as f:
        assert f.read(4)==b'glTF'
        f.seek(12)
        doc=json.loads(f.read(struct.unpack('<I4x',f.read(8))[0]))
        f.read(8)
        data=f.read()
    def read(i):
        a=doc['accessors'][i]
        b=doc['bufferViews'][a['bufferView']]
        dtype={5123:'<u2',5125:'<u4',5126:'<f4',5121:'u1'}[a['componentType']]
        offset=b.get('byteOffset',0)+a.get('byteOffset',0)
        if a['type']=='SCALAR':
            return np.frombuffer(data,dtype,a['count'],offset)
        return np.ndarray((a['count'],3),dtype,data,offset,(b.get('byteStride',12),4))
    chunks=[]
    for node in doc['nodes']:
        if node['name']=='Steering_Wheel': continue
        for p in doc['meshes'][node['mesh']]['primitives']:
            xyz=read(p['attributes']['POSITION'])[read(p['indices'])]
            if 'rotation' in node:
                assert node['rotation'][1]==1
                xyz[:,[0,2]]*=-1
            xyz+=node.get('translation',[0,0,0])
            lamp=doc['materials'][p['material']]['name'] in ('Lens','Lens_Red','Lamp_Amber','LED_Red')
            chunks.append(np.column_stack((xyz[:,[2,0,1]],np.full(len(xyz),lamp))))
    v=np.vstack(chunks)
    xyz=v[:,:3]
    xyz[:]=(xyz-xyz.min(0))/np.ptp(xyz,0)-[.5,.5,0]
    v[:,3]*=np.where(xyz[:,1]>0,1,2)+4*(xyz[:,0]<0)
    xyz*=size
    return v.astype('f4')

def roads(records,markings=None):
    # Broken lines are type corridors only: dash phase absent from waypoint export.
    batches=[]
    for a,b,l,r in records:
        p=np.array([a,b])*[1,-1,1]
        batches.append(np.column_stack((p.reshape(4,3),np.zeros(4))))
        if markings is not None: continue
        for k,(name,width) in enumerate((l,r)):
            if name=='NONE' or width<=0: continue
            across=p[:,1]-p[:,0]
            d=across/np.linalg.norm(across,axis=1,keepdims=True)*width/2
            strip=np.stack((p[:,k]-d,p[:,k]+d),1).reshape(4,3)
            strip[:,2]+=.006
            batches.append(np.column_stack((strip,np.full(4,1 if name=='Broken' else 2))))
    surface=np.array(batches,'f4')[:,[0,1,2,2,1,3]].reshape(-1,4)
    if markings is None: return surface
    xyz=np.array(markings['xyz'])*[1,-1,1]
    return np.vstack((surface,np.column_stack((xyz,np.full(len(xyz),3))))).astype('f4')

def snapshot(frame,rig,previous=None):
    base=np.eye(4)
    base[:3,3]=rig['base']
    poses=np.array(frame['poses'])@base
    fleet=rig.get('fleet',[rig]*len(poses))[:len(poses)]
    for i,actor in enumerate(fleet):
        poses[i,:3,3]+=poses[i,:3,:3]@(np.array(actor['base'])-base[:3,3])
    ids=frame['ids']
    assert len(set(ids))==len(ids)==len(poses)
    world=FLIP@poses@FLIP
    camera=FLIP@np.linalg.inv(base)@rig['sensors']['target'][0]@FLIP
    np.testing.assert_allclose(camera[:3,3],[-8,0,6],atol=1e-5)
    view=OPT@np.linalg.inv(world[0]@camera)
    local=np.linalg.inv(world[0])@world
    actors=[]
    for key,m,t in zip(ids,world,local):
        vel=None
        if previous and key in previous[1]:
            vel=(world[0,:3,:3].T@(m[:3,3]-previous[1][key][:3,3]) / ((frame['ns']-previous[0])*1e-9)).tolist()
        actors.append(dict(track=key,category='sedan',bottom=t[:3,3].tolist(),rotation=t[:3,:3].tolist(),
                           size=fleet[len(actors)]['size'],confidence=1,velocity=vel))
    sr=dict(frame=frame['frame'],ns=frame['ns'],ego=world[0].tolist(),actors=actors,
            ego_lights=[None]*3,ego_valid=[False]*3)
    return sr,(frame['ns'],dict(zip(ids,world))),view

VS="""#version 330
in vec4 vertex;
uniform mat4 now, old;
uniform vec2 scale;
out vec3 pos, prev;
flat out int zone;
void main(){
    pos=(now*vec4(vertex.xyz,1)).xyz;
    prev=(old*vec4(vertex.xyz,1)).xyz;
    zone=int(vertex.w);
    gl_Position=vec4(pos.xy*scale,1.002002*pos.z-0.2002002,pos.z);
}"""
FS="""#version 330
in vec3 pos,prev;
flat in int zone;
uniform int idx, prior;
uniform float focal;
uniform sampler2D lastZ;
uniform usampler2D lastID;
layout(location=0) out float z;
layout(location=1) out vec4 norm;
layout(location=2) out uint sem;
layout(location=3) out uint inst;
layout(location=4) out vec2 motion;
layout(location=5) out uvec4 attr;
void main(){
    z=pos.z;
    vec3 n=normalize(cross(dFdx(pos),dFdy(pos)));
    norm=vec4(dot(n,pos)>0 ? -n:n,0);
    bool fixedObject=zone<0;
    sem=fixedObject ? uint(-zone)>>16 : (idx==0 ? 1u:2u);
    inst=fixedObject ? uint(-zone)&65535u : uint(idx);
    vec2 wh=vec2(textureSize(lastZ,0));
    vec2 px=prev.xy*focal/max(prev.z,0.001)+wh*0.5;
    bool ok=prior>=0 && prev.z>0.1 && all(greaterThanEqual(px,vec2(0))) && all(lessThan(px,wh));
    if(ok) ok=texelFetch(lastID,ivec2(px),0).r==(fixedObject?inst:uint(prior))
            && abs(texelFetch(lastZ,ivec2(px),0).r-prev.z)<max(.04,prev.z*.006);
    motion=ok ? px-gl_FragCoord.xy:vec2(0);
    if(fixedObject) attr=uvec4(0,0,0,1+(ok?2:0));
    else attr=uvec4(idx==0?0:zone,idx==0?(zone==3?1:zone):0,idx==0&&zone>=2?255:0,1+(ok?2:0)+(idx==0&&zone>=2?4:0));
}"""

class Renderer:
    def __init__(self,rig,segments,markings=None,layer=None):
        ctx=gl.create_standalone_context(backend='egl')
        self.ctx=ctx
        assert min(ctx.info[k] for k in ('GL_MAX_DRAW_BUFFERS','GL_MAX_COLOR_ATTACHMENTS'))>=6
        self.program=p=ctx.program(vertex_shader=VS,fragment_shader=FS)
        p['scale'].value=(2*F/W,2*F/H)
        p['focal'].value=F
        p['lastZ'].value=0
        p['lastID'].value=1
        fixed=roads(segments,markings)
        if layer:fixed=np.vstack((fixed,mesh(layer)))
        self.mesh=[ctx.simple_vertex_array(p,ctx.buffer(v.tobytes()),'vertex')
                   for v in (fixed,sedan(rig['size']))]
        self.vehicles={tuple(rig['size']):self.mesh[1]}
        self.spec=[(1,'f4'),(4,'f2'),(1,'u2'),(1,'u4'),(2,'f2'),(4,'u1')]
        self.targets=[]
        for _ in range(2):
            tex=[ctx.texture((W,H),n,dtype=t) for n,t in self.spec]
            self.targets.append(ctx.framebuffer(tex,ctx.depth_renderbuffer((W,H))))
        ctx.enable(gl.DEPTH_TEST)
        self.last={}

    def draw(self,sr,view):
        fbo,old=self.targets
        fbo.use()
        fbo.clear()
        old.color_attachments[0].use(0)
        old.color_attachments[3].use(1)
        current={}
        for i,a in enumerate([None]+sr['actors']):
            m=np.eye(4)
            key='road'
            if a:
                m[:3,:3]=a['rotation']
                m[:3,3]=a['bottom']
                m=sr['ego']@m
                key=a['track']
            mat=view@m
            prev,prior=self.last.get(key,(mat,-1))
            current[key]=(mat,i)
            for name,val in [('now',mat),('old',prev)]:
                self.program[name].write(val.T.astype('f4').tobytes())
            self.program['idx'].value=i
            self.program['prior'].value=prior
            if not i:
                self.mesh[0].render()
            else:
                size=tuple(a['size'])
                if size not in self.vehicles:
                    buf=self.ctx.buffer(sedan(size).tobytes())
                    self.vehicles[size]=self.ctx.simple_vertex_array(self.program,buf,'vertex')
                self.vehicles[size].render()
        self.last=current
        self.targets.reverse()
        result=[np.frombuffer(t.read(),dtype).reshape(H,W,n).squeeze()
                for t,(n,dtype) in zip(fbo.color_attachments,self.spec)]
        assert self.ctx.error=='GL_NO_ERROR'
        return result
