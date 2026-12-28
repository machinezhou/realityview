'use strict';
const $=id=>document.getElementById(id);
const {load,paint,label,aspect,data}=Optics;
const {graph,layers,maps}=data;
const colors=['#54ddd5','#69aaff','#ffcd71','#bc9af8','#fea48d'];
// One macro vertex for each set of adjacent operations. Edges come from the source atlas.
const groups=[
 ['四路鱼眼','A1',0,92,247,'fish3','四个镜头同时曝光。盯住右镜头里那辆蓝车。'],
 ['车辆与道路','B1',1,92,500,'actors','从车的位置、朝向、尺寸和道路信息搭出场景。黄的是自车。'],
 ['像素编码','A2 A3 A4',0,283,247,'surround.encoder.1.2','相邻四个像素先排进通道，再从一小片邻域提取特征。'],
 ['白模分层','B2 B3',1,283,500,'depth','换到车后上方，画出距离、朝向、类别、物体编号、位移和属性。'],
 ['全局与方向','A5 A6',0,480,111,'bins','汇总四个镜头的信息，同时保留各个方向的差别。'],
 ['几何编码','B4 B5 B6',1,480,500,'stem.2.2','把几何层读成查询特征，给寻找外观提供空间线索。'],
 ['去哪里找','C1 C2 C3 C4 C5 C6',2,646,308,'weights','每个粗格向四个镜头各问四次。模型还能把一部分权重留给空槽。'],
 ['细节回采','D1 D2 D3 D4 D5 D6',2,882,94,'detail','每路只选一个候选，在更细的格子上再取一次。跨物体的细格会被拒绝。'],
 ['外观融合','E1 E2 E3 E4',2,848,342,'fuse.2','把取到的局部、周围环境和几何放到一起，形成当前帧特征。'],
 ['历史对齐','E5 H4 H5',3,848,553,'warp','从当前位置回找上一帧的记忆。白模没有有效对应时，该位置清零。'],
 ['更新记忆','E6 F1 F2 F3 H6',3,1043,342,'state','有些通道保留旧信息，有些接受新信息。更新后的记忆还会传给下一帧。'],
 ['多尺度解码','F4 F5 F6 G1',4,1213,342,'up8.2','先缩小看大范围关系，再逐层放大，把早先保留的特征接回来。'],
 ['加入细节','G2 G3 G4',2,1372,232,'detailGate','细节门控制每个位置加入多少细节。可读画面显示门控后的估计颜色，原始门值图越亮表示乘数越大。'],
 ['像素展开','G5 G6 H1',4,1530,232,'rgb.out.3','两轮重排把通道铺回像素格，最后为每个位置算出红、绿、蓝三个数。'],
 ['第三人称画面','H2',4,1630,445,'result','整帧输出已经生成。参考图没有进入网络，也没有经过生成式修复。'],
 ['辅助分数','H3',4,1372,520,'aux.1','另一条支路预测类别、灯区等训练信号。它不会把结果送回 RGB。']
].map(([title,ids,col,x,y,key,tip],i)=>({title,ids:ids.split(' '),col:colors[col],x,y,key,tip,i}));
const owner=Object.fromEntries(groups.flatMap(g=>g.ids.map(k=>[k,g])));
const taps=prefix=>Object.keys(layers).filter(k=>k===prefix||k.startsWith(prefix+'.'));
const residual=name=>[...taps(name),name];
const steps={
  A1:['fish0','fish1','fish2','fish3'],A2:taps('surround.encoder.0'),A3:taps('surround.encoder.1'),
  A4:[...taps('surround.encoder.2'),...taps('surround.encoder.3')],A5:['scene'],A6:['bins'],
  B1:['actors'],B2:['depth','normal','class','instance','flow','attributes'],B3:['planes'],
  B4:[...taps('stem.0'),...taps('stem.1')],B5:taps('stem.2'),B6:taps('down'),
  C1:['z8'],C2:['uv'],C3:taps('surround.query'),C4:['gridRight','sample','ok'],
  C5:[...taps('surround.match'),'score'],C6:['weights','null','total'],
  D1:['reduce'],D2:['z4'],D3:['pick','fineGrid'],D4:['fineOK'],D5:['mass'],D6:['detail'],
  E1:['appearance'],E2:['environment','environmentSum'],E3:['appearance','environmentSum','total'],
  E4:taps('fuse'),E5:['previous','flow','warp'],E6:['gates','reset','keep'],
  F1:['update','proposal'],F2:['warp','keep','proposal','state'],F3:['fuse.2','state'],
  F4:[...taps('middle.0'),...residual('middle.1')],
  F5:[...taps('deep.0'),...residual('deep.1'),...residual('deep.2')],F6:taps('up16'),
  G1:taps('up8'),G2:['gate','detailGate'],G3:['injected','inject','refined'],
  G4:[...taps('up4.0'),...residual('up4.1')],G5:taps('rgb.up'),G6:[...taps('rgb.body'),'bodyAdd'],
  H1:taps('rgb.out'),H2:['result'],H3:taps('aux'),H4:['grid'],H5:['historyOK'],H6:['state']
};
const short=['四路鱼眼','收拢像素','保留细纹','提取轮廓','全局均值','方向分箱',
  '场景记录','六层白模','几何通道','浅层编码','近场特征','几何查询',
  '粗格深度','镜头投影','预测偏移','取样筛选','候选打分','分配权重',
  '细节压缩','细格深度','每路选点','核对物体','视角权重','合并细节',
  '局部外观','方向环境','拼接观测','当前特征','对齐历史','两组门值',
  '候选记忆','更新记忆','时序拼接','中尺度','深层编码','恢复布局',
  '时序跳接','细节门','加入细节','共享特征','第一次展开','局部残差',
  '第二次展开','生成 RGB','辅助分数','回采坐标','有效区域','传给下帧'];
const titles=Object.fromEntries(Object.keys(graph).sort().map((id,i)=>[id,short[i]]));
const preferred={A1:'fish3',B2:'depth',C4:'sample',C6:'weights',D3:'pick',E3:'appearance'};
const nextOf=id=>Object.keys(graph).filter(k=>graph[k][0].includes(id));
const all=groups.flatMap(g=>g.ids);
let images,selected,chosen,scale=1,dx=0,dy=0,panned=false,drag=null,fit;
const small=matchMedia('(max-width:650px)');
let human=true;
const readId=g=>g.ids.find(id=>steps[id].includes(g.key))||g.ids[0];
const asPicture=(id,key)=>human&&Readout.rows[id]?'@'+id:key;
function picture(canvas,key,fill=false){
  const c=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
  c.fillStyle='#080f20';c.fillRect(0,0,w,h);
  canvas.dataset.current=key;
  if(key.startsWith('@')){
    const id=key.slice(1);
    Readout.load(id).then(img=>{
      if(canvas.dataset.current!==key)return;
      const ratio=id==='A5'?w/h:img.width/img.height;
      const a=Math.min(w,h*ratio),b=a/ratio;
      c.imageSmoothingEnabled=!['A5','A6'].includes(id);
      c.drawImage(img,(w-a)/2,(h-b)/2,a,b);c.imageSmoothingEnabled=true;
    }).catch(()=>{if(canvas.dataset.current===key){c.fillStyle='#fff';c.fillText('本地画面缺失',8,20)}});
    return;
  }
  const r=aspect(key),sx=fill?w:Math.min(w,h*r),sy=fill?h:Math.min(h,w/r);
  paint(c,images,key,(w-sx)/2,(h-sy)/2,sx,sy);
}
function thumb(key,w=224,h=126,fill=false){
  const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
  picture(canvas,key,fill);return canvas;
}
function node(tag,cls,text){
  const el=document.createElement(tag);el.className=cls;
  if(text)el.textContent=text;return el;
}
const NS='http://www.w3.org/2000/svg';
function svg(tag,attrs,parent=$('pipes')){
  const el=document.createElementNS(NS,tag);
  Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));
  parent.append(el);return el;
}
// Explicit lanes prevent the long-range detail and memory edges crossing labels.
const routes={
 '2-7':'M283 201 C283 16 680 23 823 83',
 '3-6':'M310 452 C385 360 456 324 582 305',
 '3-7':'M341 458 C480 263 690 236 820 110',
 '3-9':'M318 594 C405 671 681 651 788 576',
 '4-8':'M544 104 C696 105 735 205 827 293',
 '5-8':'M546 504 C683 503 717 412 788 354',
 '5-12':'M509 611 C735 741 1295 724 1298 349 Q1296 286 1332 268',
 '6-7':'M690 268 Q748 208 831 133',
 '7-12':'M946 86 C1130 86 1276 65 1360 174',
 '9-10':'M912 548 C1023 548 1008 476 1019 451',
 '10-9':'M1102 385 C1188 532 1083 637 918 584',
 '11-12':'M1276 327 Q1305 310 1322 273',
 '12-15':'M1372 329 L1372 466',
 '13-14':'M1584 199 C1701 128 1709 335 1644 392',
 '2-6':'M350 237 C420 237 482 253 581 299',
 '4-6':'M544 124 Q610 164 627 253'
};
const wires=[];
function buildGraph(){
  const edges=new Set();
  for(const [id,[src]] of Object.entries(graph)){
    for(const from of src)if(owner[from]!==owner[id])edges.add(owner[from].i+'-'+owner[id].i);
  }
  for(const edge of edges){
    const [a,b]=edge.split('-').map(i=>groups[i]);
    const color=edge==='10-9'?colors[3]:a.col;
    const x=a.x+58,y=a.y-7,u=b.x-59,v=b.y-6,z=(x+u)/2;
    const d=routes[edge]||['M',x,y,'C',z,y,z,v,u,v].join(' ');
    const g=svg('g',{}),history=edge==='10-9';
    const path=svg('path',{d,stroke:color,'stroke-opacity':.49,'stroke-width':1.9,'stroke-dasharray':history?'6 7':'none'},g);
    const len=path.getTotalLength(),p=path.getPointAtLength(len),q=path.getPointAtLength(len-10);
    svg('path',{d:'M-8 -4 L0 0 L-8 4',stroke:color,'stroke-width':2,
      transform:'translate('+p.x+' '+p.y+') rotate('+(Math.atan2(p.y-q.y,p.x-q.x)*180/Math.PI)+')'},g);
    const count=Math.max(1,Math.round(len/170));
    for(let j=0;j<count;j++){
      const light=svg('g',{},g);
      for(const [r,opacity] of [[10,.07],[5,.18],[2.6,1]])svg('circle',{r,fill:color,opacity},light);
      const duration=len/112+.45;
      svg('animateMotion',{path:d,dur:duration+'s',begin:(-(j+.5)/count*duration)+'s',repeatCount:'indefinite'},light);
    }
    wires.push({g,path,a,b});
  }
  for(const [x,y,text,col] of [[532,39,'保留细纹',0],[980,559,'下一帧',3],[1450,455,'仅监督',4]]){
    svg('text',{x,y,fill:colors[col],opacity:.84}).textContent=text;
  }
  for(const g of groups){
    const b=g.el=node('button','node');
    b.style.cssText='left:'+g.x+'px;top:'+g.y+'px;--tint:'+g.col;
    const t=node('span','tiles');
    t.append(thumb(asPicture(readId(g),g.key),240,g.i?160:240,!!g.i&&g.key!=='bins'));
    b.append(t,node('b','',g.title),node('span','sub',g.ids.length>1?g.ids.length+' 个模块':g.ids[0]));
    b.onpointerenter=e=>{if(!drag && e.pointerType!=='touch')peek(g)};
    b.onpointerleave=clearPeek;
    b.onfocus=()=>{if(b.matches(':focus-visible'))peek(g)};
    b.onblur=clearPeek;
    b.onclick=()=>{if(!panned)openGroup(g)};
    $('nodes').append(b);
  }
  Array.from(document.querySelectorAll('.key span')).forEach((s,i)=>s.style.setProperty('--col',colors[i]));
}
function openGroup(g){
  const k=g.ids.find(id=>steps[id].includes(g.key))||g.ids[0];
  go(k,steps[k].includes(g.key)?g.key:undefined);
}
function clearPeek(){
  $('peek').hidden=true;
  for(const g of groups){g.el.style.opacity=1;g.el.classList.remove('focus')}
  for(const w of wires){w.g.style.opacity=1;w.path.setAttribute('stroke-width',1.9)}
}
function peek(g){
  const peek=$('peek'),box=g.el.getBoundingClientRect();
  const active=new Set([g]);
  for(const w of wires){
    const hit=w.a===g||w.b===g;
    if(hit){active.add(w.a);active.add(w.b)}
    w.g.style.opacity=hit?1:.17;w.path.setAttribute('stroke-width',hit?3:1.9);
  }
  for(const n of groups){n.el.style.opacity=active.has(n)?1:.4;n.el.classList.toggle('focus',g===n)}
  peek.style.setProperty('--tint',g.col);
  peek.querySelector('strong').textContent=g.title;
  peek.querySelector('small').textContent=g.ids.length+' 个模块 ↗';
  const id=readId(g);
  picture(peek.querySelector('canvas'),asPicture(id,g.key));
  peek.querySelector('.legend').textContent=human&&Readout.rows[id]?id+' · '+Readout.rows[id][1]+' · '+Readout.rows[id][0]:label(g.key);
  peek.querySelector('p').textContent=g.tip;
  peek.hidden=false;
  peek.style.left=Math.max(8,Math.min(innerWidth-peek.offsetWidth-8,box.x>innerWidth*.5?box.left-peek.offsetWidth-15:box.right+15))+'px';
  peek.style.top=Math.max(6,Math.min(innerHeight-peek.offsetHeight-8,box.y+box.height/2-peek.offsetHeight/2))+'px';
}
function arrange(reset=false){
  if($('overview').hidden)return;
  const {width:w,height:h}=$('stage').getBoundingClientRect();
  fit=Math.min(w/1740,h/700);
  if(reset){
    scale=small.matches?Math.min(5,h/700/fit,1150/w):1;
    dx=small.matches?(1710*fit*scale-w)/2:0;dy=0;
  }
  const s=fit*scale;
  dx=Math.max(-810*s,Math.min(dx,810*s));dy=Math.max(-310*s,Math.min(dy,310*s));
  $('world').style.transform='translate('+((w-1710*s)/2+dx)+'px,'+((h-700*s)/2+dy)+'px) scale('+s+')';
}
function zoom(k,e){
  clearPeek();
  const b=$('stage').getBoundingClientRect(),x=e?e.clientX-b.x-b.width/2:0,y=e?e.clientY-b.y-b.height/2:0;
  const next=Math.max(1,Math.min(5,scale*k));
  dx=x-(x-dx)*next/scale;dy=y-(y-dy)*next/scale;scale=next;
  if(scale===1)dx=dy=0;
  arrange();
}
function toggleMotion(){
  const s=$('pipes'),paused=!s.animationsPaused();
  if(paused)s.pauseAnimations();else s.unpauseAnimations();
  const btn=$('motion');btn.textContent=paused?'▷':'Ⅱ';
  btn.title=paused?'播放流动':'暂停流动';btn.setAttribute('aria-label',btn.title);
}
function enable(){
  human=!new URLSearchParams(location.search).has('channels');
  function changeMode(){
    $('mode').textContent=human?'可读画面 ⇄':'原始通道 ⇄';
    for(const g of groups)picture(g.el.querySelector('canvas'),asPicture(readId(g),g.key),!!g.i&&g.key!=='bins');
  }
  $('mode').onclick=()=>{human=!human;changeMode()};
  changeMode();
  $('motion').onclick=toggleMotion;
  if(matchMedia('(prefers-reduced-motion: reduce)').matches)toggleMotion();
  const stage=$('stage');
  stage.onwheel=e=>{
    if(e.ctrlKey)return;
    e.preventDefault();
    const hit=groups.find(g=>g.el.contains(e.target));
    if(scale>=3 && e.deltaY<0 && hit){openGroup(hit);return}
    zoom(Math.exp(-Math.max(-210,Math.min(e.deltaY,210))*.002),e);
  };
  stage.onpointerdown=e=>{
    panned=false;drag={x:e.clientX,y:e.clientY,dx,dy};stage.classList.add('dragging');
  };
  stage.onpointermove=e=>{
    if(!drag)return;
    const x=e.clientX-drag.x,y=e.clientY-drag.y;
    if(!panned&&Math.hypot(x,y)<5)return;
    panned=true;stage.setPointerCapture(e.pointerId);clearPeek();dx=drag.dx+x;dy=drag.dy+y;arrange();
  };
  window.onpointerup=window.onpointercancel=()=>{drag=null;stage.classList.remove('dragging')};
  $('home').onclick=()=>{scale=1;dx=dy=0;arrange()};
  $('in').onclick=()=>zoom(1.33);$('out').onclick=()=>zoom(1/1.33);
  window.onresize=()=>arrange(true);
  $('notes').onclick=()=>$('help').showModal();
  document.querySelectorAll('dialog').forEach(d=>{
    d.querySelector('button').onclick=()=>d.close();d.onclick=e=>{if(e.target===d)d.close()};
  });
  $('enlarge').onclick=()=>{
    picture($('closeup').querySelector('canvas'),chosen);
    $('closeup').querySelector('.legend').textContent=$('description').textContent;
    $('closeup').showModal();
  };
  $('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
  $('back').onclick=overview;
  window.onkeydown=e=>{
    if(document.querySelector('dialog[open]'))return;
    if(e.key==='Escape'){if(selected)overview();else clearPeek()}
    if(e.key==='ArrowLeft'&&selected)step(-1);
    if(e.key==='ArrowRight'&&selected)step(1);
    if(!selected&&e.key==='0')$('home').click();
  };
  window.onhashchange=restore;
}
function step(d){go(all[(all.indexOf(selected)+d+all.length)%all.length])}
function restore(){const id=location.hash.slice(1);if(all.includes(id))go(id);else overview()}
function url(id){history.replaceState(null,'',location.href.split('#')[0]+(id?'#'+id:''))}
function overview(){
  $('readFilm').href='layers.html';selected=null;$('overview').hidden=false;$('inspect').hidden=true;
  if(location.hash)url('');arrange(!fit);window.scrollTo(0,0);
}
function go(id,key){
  clearPeek();selected=id;url(id);$('overview').hidden=true;$('inspect').hidden=false;
  const g=owner[id];
  $('inspect').style.setProperty('--tint',g.col);$('section').textContent=g.title;
  $('readFilm').href=Readout.rows[id]?'layers.html#'+id:'layers.html';
  $('strip').replaceChildren();
  for(const k of g.ids){
    const b=node('button','mini'+(k===id?' active':''));
    const prev=g.ids[g.ids.indexOf(k)-1];
    if(prev&&graph[k][0].includes(prev))b.classList.add('connected');
    const t=node('span');t.append(node('small','',k),titles[k]);
    b.append(thumb(asPicture(k,preferred[k]||steps[k].at(-1))),t);
    b.onclick=()=>go(k);
    b.onpointerenter=e=>{if(e.pointerType==='mouse')describe(k)};
    b.onpointerleave=()=>{if(k!==selected&&b.isConnected)describe(selected,key)};
    $('strip').append(b);
  }
  $('strip').querySelector('.active').scrollIntoView({block:'nearest',inline:'center'});
  window.scrollTo(0,0);describe(id,key);
}
function describe(id,key){
  const [from,page,copy]=graph[id],g=owner[id];
  $('id').textContent=copy[0].replace(/ +/g,' ');
  $('title').textContent=copy[1];$('explain').textContent=copy.slice(2).join('。')+'。';
  $('ref').href='index.html#p'+page;$('ref').textContent='打开工程图册第 '+page+' 页 ↗';
  $('fields').replaceChildren();$('ports').replaceChildren();
  for(const [title,ids] of [['输入',from],['去向',nextOf(id)]]){
    const row=node('div');row.append(node('span','',title));
    if(!ids.length)row.append(id==='H2'?'原始画面':from.length?'监督与评估':'场景记录');
    for(const k of ids){
      const btn=node('button','',k+' '+titles[k]+(k==='H6'&&id==='E5'?'（上一帧）':k==='E5'&&id==='H6'?'（下一帧）':''));
      btn.onclick=()=>go(k);row.append(btn);
    }
    $('ports').append(row);
  }
  const sourceKey=key||preferred[id]||steps[id].at(-1);
  let kept=asPicture(id,sourceKey);
  $('viewModes').hidden=!Readout.rows[id];
  $('compareLayers').href='layers.html#'+id;
  $('photo').onclick=()=>{kept='@'+id;show(kept)};
  $('channel').onclick=()=>{kept=sourceKey;show(kept)};
  const explain=op=>{
    if(op.startsWith('逐通道'))return '每个通道分别看邻域，暂时不混合其他通道。';
    if(op.startsWith('卷积 1'))return '在同一位置重新组合各通道的值。';
    if(op.startsWith('卷积'))return '读一块邻域并加权求和，寻找局部模式。'+(op.includes('步幅')?'每次移动两格，画面随之缩小。':'');
    if(op.startsWith('分组'))return '把通道分成几组，分别调整数值的中心和尺度。';
    if(op==='SiLU')return '每个数乘上自己的 sigmoid 值，负数会更靠近零。';
    if(op.startsWith('通道展开'))return '把通道里的数重排到相邻的像素位置。';
    return '把相邻像素重排进同一格的不同通道。';
  };
  const show=k=>{
    chosen=k;
    picture($('enlarge').querySelector('canvas'),k);
    const readable=k.startsWith('@');
    $('photo').classList.toggle('active',readable);
    $('channel').classList.toggle('active',!readable);
    for(const button of $('fields').children)button.classList.toggle('active',button.dataset.key===k);
    if(readable){
      const [title,type,space,note]=Readout.rows[id];
      $('description').textContent=type+'　·　'+space+'　·　'+title;
      $('operation').replaceChildren(node('span','readoutTip',note));
      return;
    }
    const mode=maps[k]?.mode;
    $('description').textContent=label(k)+(mode==='signed'?'　·　紫 负值　深蓝 零　青 正值':mode==='unit'?'　·　暗 0 → 亮 1':'');
    const op=layers[k];
    $('operation').replaceChildren();
    if(op){
      $('operation').append(op[0]+'　'+explain(op[0]),node('span','code',k+'　'+op[1].join('×')+' → '+op[2].join('×')));
    }else{
      $('operation').append(label(k),node('span','code',g.tip));
    }
  };
  for(const [i,k] of steps[id].entries()){
    const b=node('button','field');
    const op=layers[k]?.[0].split(' ')[0];
    b.title=k+' · '+label(k);b.dataset.key=k;
    b.append(thumb(k,172,97),node('span','',op||label(k).split(' · ')[0].slice(0,6)));
    b.onclick=()=>{kept=k;show(k)};b.onpointerenter=e=>{if(e.pointerType==='mouse')show(k)};
    b.onpointerleave=()=>show(kept);b.onfocus=()=>show(k);
    $('fields').append(b);
  }
  show(kept);
}
load().then(ims=>{
  images=ims;buildGraph();enable();setupProbe();$('loading').hidden=true;arrange(true);restore();
}).catch(error=>{$('loading').textContent='本地数据未读到 · '+error.message;console.error(error)});

// Five recorded samples, never arbitrary queries or nearest-neighbour attributions.
function setupProbe(){
  const points=data.trace.points, order=[0,1,3,2,4];
  const names=['左前轮','引擎盖','车门','车顶','侧窗'];
  const cameraColors=['#66b4ef','#c3a5ff','#fda28a','#62e0d3','#8491ab'];
  const pos=p=>[(p.xy[0]+.5-747)*4/3,(p.xy[1]+.5-357)*4/3];
  function marker(c,x,y,r,selected){
    c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.lineWidth=3.5;
    c.strokeStyle=selected?'#ffe48a':'#fff9c8';c.stroke();
    c.beginPath();c.arc(x,y,selected?4:6,0,Math.PI*2);c.fillStyle='#ffce72';c.fill();
  }
  let active=3;
  function choose(i){
    active=i;
    const p=points[i],[a,b,u,v]=p.source,[x,y]=p.samples[a][b];
    const compare=$('compare').value;
    const source=$('source').getContext('2d');
    const left=Math.min(Math.max(0,u-128),384),top=Math.min(Math.max(0,v-72),496);
    source.drawImage(images['fish'+a],left,top,256,144,0,0,640,360);
    marker(source,(x+.5-left)*2.5,(y+.5-top)*2.5,18,true);
    const selected=pos(p);
    for(const [id,key] of [['target','result'],['compareView',compare]]){
      const c=$(id).getContext('2d');
      c.drawImage(images[key],747,357,480,270,0,0,640,360);
      if(id==='target')for(const point of points)if(point!==p)marker(c,...pos(point),12,false);
      marker(c,...selected,21,true);
    }
    for(const [k,el] of document.querySelectorAll('.value').entries()){
      const color=[p.patch[9][9],p.rgb,compare==='parent'?p.parent:p.gt][k];
      const chip=node('i');chip.style.background='rgb('+color.join(',')+')';
      el.replaceChildren(chip,'RGB '+color.join(' '),' · '+(k?p.xy.join(', '):[x,y].map(n=>n.toFixed(1)).join(', ')));
    }
    for(const [j,btn] of Array.from($('pickers').children).entries())btn.classList.toggle('active',order[j]===i);
    $('numbers').replaceChildren('白模轴深',node('strong','',p.depth.toFixed(2)+' m'),'最大候选',
      node('strong','','右 '+(b+1)+' / '+(p.weights[a][b]*100).toFixed(1)+'%'),'细节门',node('strong','',p.gate.toFixed(3)));
    $('key').replaceChildren();$('measure').replaceChildren();
    const sums=p.weights.map(v=>v.reduce((a,b)=>a+b,0));sums.push(1-sums.reduce((a,b)=>a+b,0));
    sums.forEach((w,j)=>{
      const chip=node('i'),name=node('span','',['前','后','左','右','空槽'][j]+' '+(w*100).toFixed(1)+'%');
      chip.style.background=name.style.color=cameraColors[j];chip.style.width=w*100+'%';
      $('measure').append(chip);$('key').append(name);
    });
  }
  for(const i of order){
    const btn=node('button','',names[i]);btn.onclick=()=>choose(i);$('pickers').append(btn);
  }
  $('target').onclick=e=>{
    const r=$('target').getBoundingClientRect(),x=(e.clientX-r.x)*640/r.width,y=(e.clientY-r.y)*360/r.height;
    const d=points.map(p=>{const [a,b]=pos(p);return Math.hypot(x-a,y-b)});
    if(Math.min(...d)<46)choose(d.indexOf(Math.min(...d)));
  };
  $('compare').onchange=()=>choose(active);
  $('probeOpen').onclick=()=>{choose(active);$('probe').showModal()};
  $('traceLink').onclick=()=>{$('probe').close()};
}
