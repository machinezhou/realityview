from scipy.spatial.transform import Rotation
from night_data import *
from common import camera,frame,rays,cv
from synthetic import setup
from paired_depth import geometry
from night_wide import polar
from night_refine import field,wide_table
from night_media import PAIR,SINGLE
rig=camera()
t,c,x,y=48,3,353,402
p=(c,y,x)
d=np.load(PRIOR/'distance/048.npy')
z=d[c]
s=source_class(t)[c]
im=frame(t)[c]
_,idx,fac,_=setup(rig)
maps,mt=polar(rig)
nom,v=rays()
u=np.stack([nom@m[:3,:3].T for m in rig['mounts']])
np.set_printoptions(precision=2,suppress=True,linewidth=144)

from paired_common import pixels
from roadview import samples
import json
root=ROOT/'runs/slope01'
recs=[]
for mode in ('vision','pose_control'):
 for item in meta(root/mode/'manifest.json')['records']:
  path=root/mode/(item['name']+'.npz')
  assert digest(path)==item['sha256']
  f=dict(np.load(path))
  if item['name'] in ('base','single') and mode=='vision':
   k='joint' if item['name']=='base' else 'depth'
   assert digest(BASE/k/'048.npz')==meta(BASE/k/'frozen.json')['frames'][48]
   o=np.load(BASE/k/'048.npz')
   assert np.array_equal(f['z'],o['z']) and np.array_equal(f['conf'],o['confidence'])
  for j0 in (6,7):
   j=np.where(f['indices']==j0)[0][0]
   a=nom[y,x]@Rotation.from_euler('YX',[item['yaw']*(1 if j0==7 else -1),-14.],degrees=True).as_matrix()
   b=a@f['intr'][j0].T
   i,h=np.rint(b[:2]/b[2]).astype(int)
   if not (0<=i<504 and 0<=h<294):continue
   val=f['raw'][j,h,i]
   recs.append(dict(mode=mode,test=item['name'],tangent=j0,i=int(i),h=int(h),raw_z=float(val),
             raw_range=float(val/a[2]),metric_scale=float(f['scale']),range_m=float(f['z'][j,h,i]/a[2]),score=float(f['conf'][j,h,i])))
for case in meta(root/'direct/manifest.json')['records']:
 path=root/'direct'/(case['name']+'.npz')
 assert digest(path)==case['hash']
 f=np.load(path)
 i,h=207,256
 fac2=np.linalg.norm(np.linalg.inv(f['k'])@[i,h,1])
 assert np.array_equal(f['pixels'][h,i],im[y,x,::-1])
 recs.append(dict(mode='perspective',test=case['name'],raw_range=float(f['raw_z'][h,i]*fac2),
             metric_scale=case['scale'],range_m=float(f['z'][h,i]*fac2),score=float(f['score'][h,i])))
f=np.load(root/'vision/base.npz')
a=idx[c]
raw_range=f['raw'].ravel()[a]/np.maximum(fac[c],1e-6)
r=f['z'].ravel()[a]/np.maximum(fac[c],1e-6)
rendered=np.load(PAIR/'distance/048.npy')[c]
assert r[y,x]==rendered[y,x]
yy,xx=np.mgrid[:768,:768]
groups={}
for title,m in [('rail',(s==5)&(z<10)),('grass',(s==23)&(z>40)&(z<60)),('pavement',(s==2)&(z<10))]:
 m &= (abs(xx-x)<=15)&(abs(yy-y)<=25)&(a>=0)
 groups[title]=dict(n=int(m.sum()),ref=float(np.median(z[m])),scaled_median=float(np.median(r[m])),
       raw_median=float(np.median(raw_range[m])),raw_max=float(raw_range[m].max()),accepted=int(((rendered>0)&m).sum()))
pose=np.load(PRIOR/'study/native5/pose.npy')
world=pose[48]@np.r_[rig['mounts'][c,:3,3]+samples(rig)[1][p]*z[y,x],1]
rows=[]
for k in range(49):
 dp=np.load(PRIOR/f'distance/{k:03}.npy')
 w=np.linalg.inv(pose[k])@world
 for j,m in enumerate(rig['mounts']):
  ray=(np.linalg.inv(m)@w)[:3];dist=np.linalg.norm(ray)
  b=pixels(ray)
  if np.linalg.norm(b-383.5)>=384: continue
  l,h=np.rint(b).astype(int)
  if abs(dp[j,h,l]-dist)>1:continue
  pred=np.load(PAIR/f'distance/{k:03d}.npy')[j,h,l]
  rows.append(dict(t=k,c=j,x=int(l),y=int(h),truth=float(dp[j,h,l]),estimate=float(pred)))
check=meta(ROOT/'runs/night01/point.json')
res=dict(recorded=check,experiments=recs,neighborhood=groups,history_depth_supported=rows,
    input_pixel=[353,402],projected=maps[6]['uv'][121,325].tolist(),expected_z=float(z[y,x]*fac[p]),
    factor=float(fac[p]),raw=float(raw_range[y,x]),delivered=float(rendered[y,x]),
    column=[dict(y=i,category=int(s[i,x]),truth=float(z[i,x]),raw=float(raw_range[i,x]),after_scale=float(r[i,x]),
         score=float(f['conf'].flat[a[i,x]]),delivered=float(rendered[i,x])) for i in range(391,422)])
(root/'result.json').write_text(json.dumps(res,indent=2))
print('neighborhood',groups,len(rows),min(t['estimate'] for t in rows),max(t['estimate'] for t in rows))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
fig=plt.figure(figsize=(12.6,5.35),dpi=125,facecolor='#f7f9fb')
fig.text(.035,.902,'桥边草坡   /   右鱼眼 4.8 秒',fontproperties=bold,fontsize=20,color='#132f45')
fig.text(.035,.82,'左图为原图局部放大，白线穿过同一列像素。右图按相同行号对齐，横轴是离镜头的距离。',fontproperties=font,fontsize=13,color='#425c70')
ax=fig.add_axes([.035,.185,.424,.565])
ax.imshow(im[391:422,323:384,::-1],extent=(322.5,383.5,421.5,390.5),interpolation='nearest',aspect='auto')
ax.axvline(x,color='white',lw=1.3,ls=(0,(3,2)))
ax.scatter([x],[402],edgecolors='#762000',facecolors='none',linewidths=4,s=140)
ax.scatter([x],[402],edgecolors='#ffd043',facecolors='none',linewidths=2,s=140)
ax.set_axis_off()
ax=fig.add_axes([.512,.185,.45,.565],facecolor='#fff')
Y=np.arange(391,422)
ax.set(xlim=(0,62),ylim=(421.5,390.5),yticks=[392,397,402,407,412,417,421])
ax.grid(color='#dfe7ed',lw=.7)
ax.axhline(402,c='#deb653',lw=1.45,ls='--')
for col,d0 in [('#136569',z),('#bc4b28',raw_range)]:
 ax.plot(d0[Y,x],Y,'o-',c=col,ms=3,lw=1.6)
 ax.scatter([d0[402,x]],[402],c=col,edgecolors='white',s=65,zorder=5)
 ax.annotate(f'{d0[402,x]:.2f} 米',(d0[402,x],402),xytext=(10,3),textcoords='offset points',fontproperties=bold,fontsize=12,color=col)
for side in ax.spines.values():side.set_visible(False)
ax.tick_params(colors='#425c70',length=0,pad=7,labelsize=10)
fig.text(.035,.083,'黄圈标出鱼眼像素 (353, 402)',fontproperties=font,fontsize=12,color='#425c70')
fig.text(.515,.065,'●  模拟器真值',fontproperties=bold,fontsize=12,color='#136569')
fig.text(.68,.065,'●  Pi3X 原始预测（换算为射线距离）',fontproperties=bold,fontsize=12,color='#bc4b28')
fig.savefig(root/'column.png')
