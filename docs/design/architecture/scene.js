(function(){
'use strict';
const $=id=>document.getElementById(id);
const field=document.documentElement.dataset.field;
let loadingField=Boolean(field)&&(location.protocol==='file:'||field==='field/');
const cache=new Map();
const mint='#64e0d1',blue='#96bcff',gold='#ffcc75',white='#edf5ff';
const accents=[mint,blue,gold];
let source='sim',data,sim,graph,selected=0,item=0,clock,turn=0,zoom=null,shown;
const board=(w=1280,h=720)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};
function line(c,points,color,width=2){
  c.beginPath();for(const [x,y] of points)c.lineTo(x,y);
  c.strokeStyle=color;c.lineWidth=width;c.stroke();
}
function text(c,label,x,y,color=white,size=26,align='left'){
  c.fillStyle=color;c.textAlign=align;c.font='500 '+size+'px "Noto Sans CJK SC",sans-serif';c.fillText(label,x,y);
}
function fill(c,col,x,y,w,h){c.fillStyle=col;c.fillRect(x,y,w,h)}
function dot(c,x,y,r,col){
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.fill();
}
function marker(c,x,y,color,size){
  c.beginPath();c.arc(x,y,size,0,Math.PI*2);c.strokeStyle='#071221';c.lineWidth=4;c.stroke();
  c.lineWidth=2;c.strokeStyle=color;c.stroke();dot(c,x,y,1.5,color);
}
function renderPlan(c,key,d){
  const f=key==='rig'?42:24,y0=key==='rig'?332:350;
  const at=(x,y)=>[640-y*f,y0-x*f];
  for(let i=-28;i<=28;i++){
    const color=i%5===0?'#27415a':'#172a3f';
    line(c,[at(i,-28),at(i,28)],color,1);
    line(c,[at(-20,i),at(20,i)],color,1);
  }
  if(key==='cloud'){
    for(const [x,y,z] of d.cloud){
      const [u,v]=at(x,y);
      fill(c,z<.2?'#648ba8':z<1.9?mint:gold,u,v,3,3);
    }
  }
  if(key==='map'){
    for(const a of d.lines)line(c,a.map(p=>at(...p)),'#899bb7',2.5);
    for(const [x,y,kind] of d.nearMap)dot(c,...at(x,y),kind===7?10:5,'rgb('+d.palette[kind].join(',')+')');
  }
  if(key==='rig'){
    const [x,y]=at(-8,0);line(c,[[x-860,y-615],[x,y],[x+860,y-615]],'#625331',2);
    dot(c,x,y,10,gold);text(c,'跟车机位   +6 m',x+24,y+6,gold,25);
  }
  for(const [i,[x,y,l,w,angle]] of d.actors.entries()){
    const [u,v]=at(x,y),col=i===0?gold:mint;
    c.save();c.translate(u,v);c.rotate(-angle);
    fill(c,col,-w*f/2,-l*f/2,w*f,l*f);
    fill(c,'#12253a',-w*f*.39,-l*f*.25,w*f*.78,l*f*.49);
    fill(c,'#142334',-w*f*.31,-l*f*.405,w*f*.62,5);
    c.restore();
    if(key==='vehicles'&&u>40&&u<1240&&v>35&&v<690){
      text(c,i?'#'+(i+1):'自车',u,v+8,col,18,'center');
    }
  }
  if(key==='rig'){
    for(const [i,[,u,v,,yaw]] of d.rig.entries()){
      const [x,y]=at(u,-v),a=yaw*Math.PI/180;
      c.beginPath();c.moveTo(x,y);c.arc(x,y,133,a-Math.PI,a);
      c.closePath();c.fillStyle='#63ebdf18';c.fill();c.strokeStyle='#60bfc088';c.lineWidth=1.6;c.stroke();
      dot(c,x,y,7,mint);text(c,['前','后','左','右'][i],x+Math.sin(a)*160,y-Math.cos(a)*159+7,mint,25,'center');
    }
  }
  fill(c,'#071421db',16,16,196,54);text(c,'↑   自车前方',37,53,white,26);
  line(c,[[48,641],[48,652],[48+5*f,652],[48+5*f,641]],white,3);
  text(c,'5 m',48,690,white,22);
}
function montage(c,ims,names,cols){
  const rows=Math.ceil(ims.length/cols),w=1280/cols,h=720/rows;
  for(const [j,img] of ims.entries()){
    const x=j%cols*w,y=Math.floor(j/cols)*h;
    const k=Math.min((w-8)/img.width,(h-8)/img.height);
    fill(c,'#091628',x+3,y+3,w-6,h-6);
    c.drawImage(img,x+(w-img.width*k)/2,y+(h-img.height*k)/2,img.width*k,img.height*k);
    text(c,names[j],x+16,y+40,mint,23);
  }
}
function fieldChart(c){
  const groups=[
    ['01–02','轴深','有效位  /  对数轴深'],
    ['03–07','类别与实例','道路、车辆、类别值、自车、编号边界'],
    ['08–10','灯具','灯区、区域 5、区域 6'],
    ['11–13','道路与时序','标线类型、覆盖率、历史有效位'],
    ['14–16','法线','相机坐标下的三个分量'],
    ['17–22','自车灯态','三个状态与三个有效位，限自车灯区'],
    ['23–24','像素位置','归一化的横纵坐标']
  ];
  text(c,'G-BUFFER    /    24 CHANNELS',56,66,mint,26);
  for(const [j,[id,key,value]] of groups.entries()){
    const y=j*82+101;
    fill(c,j%2?'#0f1d30':'#12253a',48,y,1184,76);
    text(c,id,72,y+49,gold,28);text(c,key,268,y+49,white,29);text(c,value,548,y+49,'#bcd0e4',27);
  }
}
function registry(c,d,isSim){
  const names=['未知','道路','车辆','建筑','路灯','信号灯','标志牌','植被','墙体','围栏','护栏','其他杆件','行人'];
  const forms=isSim?['','三角网格','通用轿车','体块','灯杆与灯臂','体块','体块','树或灌木','体块','边框与端柱','横梁与端柱','杆体']:
    ['','拟合路面','自车与停车代理','局部立面','杆体','','','树或粗几何','','','','杆体'];
  for(const [j,label] of ['类别','白模形状','本帧可见像素'].entries())text(c,label,[100,405,1170][j],52,mint,25,j===2?'right':'left');
  for(let i=1;i<names.length;i++){
    const y=74+(i-1)*52,form=forms[i],color=form?white:'#8598b3';
    fill(c,i%2?'#12253a':'#0d1d32',52,y,1176,50);
    if(form)fill(c,'rgb('+d.palette[i].join(',')+')',100,y+14,22,22);
    text(c,names[i],147,y+35,color,27);
    text(c,form||'未接入',405,y+35,color,27);
    text(c,form?d.classes[i].toLocaleString('zh-CN'):'—',1170,y+35,form?gold:color,28,'right');
  }
}
function pathFor(key,name){
  if(name==='sim'){
    if(/^(fish[0-3]|result|reference)$/.test(key))return 'tensors/'+key+'.webp';
    if(/^(without|delta|geometry|parts|truth|prediction|building|vegetation|marking)$/.test(key))return 'scene/examples/'+key+'.webp';
    return 'scene/'+key+'.webp';
  }
  return field+name+'/'+key+(/^raw/.test(key)?'.jpg':'.webp');
}
function asset(key,name=source){
  const id=name+'/'+key;
  if(cache.has(id))return cache.get(id);
  const task=(async()=>{
    const d=name==='sim'?RV_SIM:RV_PARK[name];
    const sheet=board(),c=sheet.getContext('2d');
    fill(c,'#071321',0,0,1280,720);
    if(['rig','map','vehicles','cloud'].includes(key))renderPlan(c,key,d);
    else if(key==='planes')fieldChart(c);
    else if(key==='registry')registry(c,d,name==='sim');
    else if(key.startsWith('area-')){
      const [frame,mask]=await Promise.all([asset('truth',name),asset(key.slice(5),name)]);
      c.globalAlpha=.56;c.drawImage(frame,0,0);
      c.globalCompositeOperation='screen';c.globalAlpha=.86;c.drawImage(mask,0,0);
    }
    else if(key==='batch'||key==='grid'){
      const grid=key==='grid';
      const keys=grid?['fish0','fish1','fish2','fish3']:['grid','depth','normal','class','id','flow','paint','light'];
      const frames=await Promise.all(keys.map(k=>asset(k,name)));
      if(!grid){
        const chip=board(),s=chip.getContext('2d');
        fill(s,'#112339',0,0,1280,720);
        text(s,name==='sim'?'0   0   0     /     1   1   1':'0   0   0     /     0   0   0',640,346,gold,72,'center');
        text(s,name==='sim'?'关闭    /    已知':'未知    /    无有效位',640,476,white,55,'center');frames.push(chip);
      }
      montage(c,frames,grid?['前','后','左','右']:['四路 RGB','轴深','法线','类别','实例','运动','属性 · 标线','属性 · 灯区','自车信号'],grid?2:3);
    }else if(key==='fishPoint'||key==='targetPoint'){
      const fish=key==='fishPoint';
      const im=await asset(fish?'fish3':'reference',name);
      const dest=board(im.width,im.height),p=dest.getContext('2d');p.drawImage(im,0,0);
      if(fish){
        marker(p,447,361,gold,10);
        dot(p,...d.wheel.uv,2.5,mint);
      }else marker(p,892,532,gold,16);
      return dest;
    }else{
      return new Promise((resolve,reject)=>{
        const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error(key));
        img.src=pathFor(key,name);
      });
    }
    return sheet;
  })();
  cache.set(id,task);
  return task;
}
function rect(canvas,img,q,side){
  const ctx=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
  ctx.fillStyle='#050b13';ctx.fillRect(0,0,W,H);
  const focused=focusOf(q);
  let w=img.width,h=img.height,x=0,y=0;
  if(focused==='car'){x=742;y=350;w=480;h=270}
  if(focused==='point'){
    [x,y,w,h]=side===0?[295,256,256,144]:[742,350,480,270];
  }
  if(Array.isArray(focused)){
    const [cx,cy]=focused[side];
    w=img.width*.4;h=img.height*.4;
    x=Math.max(0,Math.min(img.width-w,cx*img.width-w/2));
    y=Math.max(0,Math.min(img.height-h,cy*img.height-h/2));
  }
  const scale=Math.min(W/w,H/h);
  ctx.imageSmoothingEnabled=scale<3.3;
  ctx.drawImage(img,x,y,w,h,(W-w*scale)/2,(H-h*scale)/2,w*scale,h*scale);
}
function thumb(canvas,img){
  const c=canvas.getContext('2d'),k=Math.min(canvas.width/img.width,canvas.height/img.height);
  c.drawImage(img,(canvas.width-k*img.width)/2,(canvas.height-k*img.height)/2,k*img.width,k*img.height);
}
function button(title,fn){
  const b=document.createElement('button');b.textContent=title;b.onclick=fn;return b;
}
function preview(b,j,k=0){
  b.onpointerenter=e=>{if(e.pointerType==='mouse'&&!clock)show(j,k)};
  b.onpointerleave=()=>{if(!clock)show(selected,item)};
}
function select(j,k,reset=true){
  if(reset)pause();
  selected=j;item=k;zoom=null;
  const g=graph[j];
  history.replaceState(null,'','#'+source+'-'+g.id+'-'+k);
  $('topics').replaceChildren();
  g.items.forEach((q,i)=>{
    const b=button(q.tab,()=>select(j,i));b.classList.toggle('chosen',k===i);
    preview(b,j,i);$('topics').append(b);
  });
  const b=$('topics').querySelector('.chosen');
  $('topics').scrollLeft+=b.getBoundingClientRect().left-$('topics').getBoundingClientRect().left-50;
  const tray=$('track'),active=g.button;
  tray.scrollLeft=Math.max(0,active.offsetLeft-tray.clientWidth/2+active.offsetWidth/2);
  show(j,k);
}
function focusOf(q){return zoom==='all'?null:(zoom||q?.focus)}
function status(){
  const focus=focusOf(shown?.q);
  $('magnify').textContent=focus?'恢复全图':'放大局部';
  document.querySelector('.pair').classList.toggle('zoom',!!focus);
}
function redraw(){
  if(!shown)return;
  const {q,a,b}=shown;
  rect($('source'),a,q,0);rect($('output'),b,q,1);status();
}
async function show(j,k){
  const g=graph[j],q=g.items[k],seq=++turn;
  graph.forEach((el,i)=>el.button.classList.toggle('chosen',i===j));
  for(const [i,b] of Array.from($('topics').children).entries())b.classList.toggle('chosen',j===selected&&k===i);
  $('scene').style.setProperty('--accent',accents[j<3?0:j<6?1:2]);
  const validation=sim&&g.id==='V'&&k>=2;
  $('context').textContent=(validation?'CARLA  /  TOWN 05':sim?'CARLA  /  TOWN 04':source==='park14'?'PARKOCC  /  14':'PARKOCC  /  19')+'    ·    '+String(data.frame).padStart(3,'0')+'    /    '+g.id+'  '+g.title;
  $('headline').textContent=q.heading;$('explanation').textContent=q.text;
  $('metric').textContent=q.value;$('definition').textContent=q.desc;
  $('leftLabel').textContent=q.a[1];$('leftTag').textContent=q.a[2];
  $('rightLabel').textContent=q.b[1];$('rightTag').textContent=q.b[2];
  $('inside').href='flow.html#'+g.link;$('inside').textContent=sim?'展开内部 '+g.link+' ↗':'对照仿真模块 '+g.link+' ↗';
  $('code').textContent=validation?'distance_pairs.py · count_edges / summarize':
    q.b[0]==='geometry'?'wheel_geometry.py · VehicleMesh / replay':
    ['without','delta'].includes(q.b[0])?'wheel_response.py · run / stats':
    q.a[0]==='parts'?'vehicle_parts.py · parts / check':
    q.a[0]==='registry'?'scene_classes.py · record  /  scenery.py · shape':g.source;
  $('count').textContent=(graph.slice(0,j).reduce((n,g)=>n+g.items.length,0)+k+1)+' / '+graph.reduce((n,g)=>n+g.items.length,0);
  try{
    const [a,b]=await Promise.all([asset(q.a[0]),asset(q.b[0])]);
    if(seq!==turn)return;
    if(shown?.q!==q)zoom=null;
    shown={q,a,b};$('failure').hidden=true;redraw();
  }catch(e){
    if(seq===turn){$('failure').hidden=false;$('failure').textContent='找不到本地文件 '+e.message;pause()}
  }
}
function magnify(side,e){
  if(!shown)return;
  pause();
  if(focusOf(shown.q)){
    zoom=shown.q.focus?'all':null;
  }else if(!e&&shown.q.focus){
    zoom=null;
  }else{
    let u=.5,v=.5;
    if(e){
      const image=side===0?shown.a:shown.b,box=e.target.getBoundingClientRect();
      const scale=Math.min(box.width/image.width,box.height/image.height);
      u+=(e.clientX-box.left-box.width/2)/(image.width*scale);
      v+=(e.clientY-box.top-box.height/2)/(image.height*scale);
    }
    zoom=[[u,v],[u,v]];
    if(shown.a.width!==shown.b.width||shown.a.height!==shown.b.height)zoom[1-side]=[.5,.5];
  }
  redraw();
}
function setup(name,stage='M',page=0){
  pause();source=name;sim=source==='sim';data=sim?RV_SIM:RV_PARK[source];
  graph=sceneSteps(data,sim);
  document.querySelectorAll('[data-case]').forEach(b=>b.classList.toggle('chosen',name===b.dataset.case));
  $('chain').querySelectorAll('button').forEach(el=>el.remove());
  graph.forEach((g,j)=>{
    const b=button('',()=>select(j,0));b.title=g.title;
    b.style.setProperty('--node',accents[j<3?0:j<6?1:2]);
    b.style.gridColumn=j<6?j%3+1:j-2;
    if(j<6)b.style.gridRow=1+Math.floor(j/3);
    const sheet=board(240,135),label=document.createElement('span');
    const code=document.createElement('small'),title=document.createElement('b');
    code.textContent=g.id+' / '+g.stage;title.textContent=g.title;
    label.append(code,title);b.append(sheet,label);preview(b,j,0);g.button=b;$('chain').append(b);
    asset(g.thumb).then(im=>thumb(sheet,im)).catch(()=>{b.title='预览不可用'});
  });
  $('scope').textContent=sim?'4.4 万帧侧方补训 M · 同刻仿真参考只作评估':'4.4 万帧侧方补训 M · 仅近地部分有独立观测 · 无第三人称真值';
  const j=Math.max(0,graph.findIndex(g=>g.id===stage));
  select(j,graph[j].items[page]?page:0);
}
function advance(delta){
  let j=selected,k=item+delta;
  if(k<0){j=(j+graph.length-1)%graph.length;k=graph[j].items.length-1}
  else if(k>=graph[j].items.length){
    if(clock&&j===graph.length-1){pause();return}
    j=(j+1)%graph.length;k=0;
  }
  select(j,k,false);
}
function pause(){clearInterval(clock);clock=null;$('play').textContent='▶ 顺序看'}
function play(){
  if(clock){pause();return}
  if(selected===graph.length-1&&item===graph[selected].items.length-1)select(0,0);
  clock=setInterval(()=>advance(1),6000);$('play').textContent='Ⅱ 暂停';
}
function restore(){
  const [name,id,idx]=location.hash.slice(1).split('-');
  if(name==='park14'||name==='park19'){
    if(!globalThis.RV_PARK?.[name]){
      if(loadingField)return;
      setup('sim');
      $('scope').textContent='本地实景素材不可用，已切换到 CARLA 仿真。';
      return;
    }
    setup(name,id,Number(idx));return;
  }
  setup('sim',id,Number(idx));
}
$('source').onclick=e=>magnify(0,e);$('output').onclick=e=>magnify(1,e);$('magnify').onclick=()=>magnify(0);
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('desk').requestFullscreen();
$('how').onclick=()=>{pause();$('guide').showModal()};$('close').onclick=()=>$('guide').close();
$('back').onclick=()=>{pause();advance(-1)};$('next').onclick=()=>{pause();advance(1)};$('play').onclick=play;
document.querySelectorAll('[data-case]').forEach(b=>b.onclick=()=>{
  const page=graph[selected],name=b.dataset.case;
  const next=sceneSteps(name==='sim'?RV_SIM:RV_PARK[name],name==='sim')[selected];
  setup(name,page.id,Math.max(0,next.items.findIndex(q=>q.tab===page.items[item].tab)));
});
window.onhashchange=restore;
document.onvisibilitychange=()=>{if(document.hidden)pause()};
window.onkeydown=e=>{
  if(e.altKey||e.metaKey||e.ctrlKey||$('guide').open)return;
  if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();pause();advance(e.key==='ArrowLeft'?-1:1)}
  if(e.key===' '){e.preventDefault();play()}
};
restore();
if(loadingField){
  const extra=document.createElement('script');
  extra.src=field+'catalog.js';
  extra.onload=extra.onerror=()=>{
    loadingField=false;
    for(const b of $('cases').children){
      if(b.dataset.case!=='sim')b.hidden=!globalThis.RV_PARK?.[b.dataset.case];
    }
    if(!graph||location.hash.startsWith('#park'))restore();
  };
  document.head.append(extra);
}
})();
