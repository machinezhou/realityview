// Shared viewer for the recorded CARLA frame. No requests, WebGL or server required.
(function(root){
'use strict';
const data=root.RV_SAMPLE;
const files=Object.keys(data.files);
function load(){
  return Promise.all(files.map(f=>new Promise((resolve,reject)=>{
    const image=new Image();
    image.onload=()=>resolve([f.split('.')[0],image]);
    image.onerror=()=>reject(new Error(f));
    image.src='tensors/'+f;
  }))).then(rows=>Object.fromEntries(rows));
}
function aspect(key){
  return data.maps[key]?.aspect ?? (key.startsWith('fish') ? 1 : 16/9);
}
function actors(c,x,y,w,h){
  c.save(); c.translate(x+w*.5,y+h*.48);c.scale(w/22,-h/13);
  c.fillStyle='#101e35'; c.fillRect(-11,-6.8,22,13);
  c.lineWidth=.043;c.strokeStyle='#27405a';
  for(let i=-11;i<=11;i++){
    c.beginPath();c.moveTo(i,-7);c.lineTo(i,7);c.moveTo(-11,i);c.lineTo(11,i);c.stroke();
  }
  data.actors.forEach(([[u,v],[a,b],r],i)=>{
    c.save();c.translate(-v,u);c.rotate(Math.atan2(r[1][0],r[0][0]));
    c.fillStyle=i?'#69dfe3':'#ffd26e';c.fillRect(-b/2,-a/2,b,a);
    c.fillStyle='#17283b';c.fillRect(-b*.38,-a*.24,b*.76,a*.43);
    c.fillRect(-b*.33,a*.34,b*.66,.16);c.restore();
  });
  c.restore();
}
function paint(c,ims,key,x,y,w,h){
  if(key==='actors') return actors(c,x,y,w,h);
  const meta=data.maps[key];
  if(!meta) return c.drawImage(ims[key],x,y,w,h);
  const i=meta.index;
  c.drawImage(ims.values,256*(i%8),144*(i>>3),256,144,x,y,w,h);
}
function label(key){
  if(data.maps[key])return data.maps[key].label;
  if(key.startsWith('fish')) return ['前','后','左','右'][Number(key[4])]+'鱼眼 · 原始 RGB';
  return {actors:'俯视示意 · 车辆位置和朝向',result:'补训 M · 原始 RGB',reference:'CARLA 参考图 · 仅评估',parent:'四万帧 M · 原始 RGB'}[key];
}
root.Optics={load,paint,label,aspect,data};
})(globalThis);
