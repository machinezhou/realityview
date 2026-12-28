(function(){
'use strict';
const {rows,sets,ids,tone,names,reference,load,neighbourhood}=Readout;
const $=id=>document.getElementById(id);
const option=(name,value)=>new Option(name,value);
const graph=Optics.data.graph;
const canvas=$('image');
const sameSpace=id=>({鱼眼:'fish',全局:'global',方向:'directions',俯视:'plan'})[rows[id]?.[2]]||'target';
const hasSpatial=id=>['target','fish'].includes(sameSpace(id));
const short=id=>names[id]||graph[id][2][1].replace(' near','');
let current='A3',pin='auto',zoom='car',neighbours=false,wipe=false,clock=null;
let revision=0,leftFrame,rightFrame,leftId;
function make(text,fn,tip){
  const el=document.createElement('button');el.textContent=text;el.onclick=fn;
  if(tip)el.title=tip;return el;
}
function match(){return pin==='method'?current:pin==='auto'?reference(current):pin}
function status(id,around=neighbours){return id==='ref'?'仅对照':rows[id][1]+(neighbourhood.has(id)?(around?' · 3×3':' · 单格'):'')}
function crop(id,mode){
  if(mode==='all'||!hasSpatial(id))return null;
  // Matched screen crops for the fixed CARLA frame. Switching projection changes visibility.
  const source=sameSpace(id)==='fish';
  const roi=source?{car:[300,262,240],wheel:[315,339,100],window:[334,280,132]}:
                   {car:[742,350,480],wheel:[800,478,198],window:[902,406,242]};
  const [x,y,w]=roi[mode],W=source?640:1280,H=source?640:720;
  return [x/W,y/H,w/W,w*9/16/H];
}
function draw(ctx,id,frame,x,y,w,h,mode){
  const r=crop(id,mode);
  ctx.save();ctx.fillStyle='#060c16';ctx.fillRect(x,y,w,h);
  ctx.imageSmoothingEnabled=(!r||frame.width*r[2]>w/3)&&!['A5','A6'].includes(id);
  if(r){
    ctx.drawImage(frame,r[0]*frame.width,r[1]*frame.height,r[2]*frame.width,r[3]*frame.height,x,y,w,h);
  }else{
    const aspect=id==='A5'?16/9:frame.width/frame.height;
    const u=Math.min(w,h*aspect),v=u/aspect;
    ctx.drawImage(frame,x+(w-u)/2,y+(h-v)/2,u,v);
  }
  ctx.restore();
}
function paint(){
  if(!leftFrame||!rightFrame)return;
  const ctx=canvas.getContext('2d'),joined=wipe&&sameSpace(current)===sameSpace(leftId);
  const stacked=innerWidth<=690&&!joined;
  const w=joined?1280:960,h=w*9/16;
  canvas.width=joined||stacked?w:w*2+6;canvas.height=stacked?2*h+6:h;
  canvas.classList.toggle('join',joined);
  $('cut').hidden=!joined;
  const mode=hasSpatial(current)?zoom:'all';
  if(joined){
    $('cut').style.width=canvas.clientWidth+'px';
    $('cut').style.left=canvas.offsetLeft+'px';
  }
  draw(ctx,leftId,leftFrame,0,0,w,h,mode);
  if(joined){
    const cut=Number($('cut').value)*w/1000;
    ctx.save();ctx.beginPath();ctx.rect(cut,0,w-cut,h);ctx.clip();
    draw(ctx,current,rightFrame,0,0,w,h,mode);ctx.restore();
    ctx.fillStyle='#ffda75';ctx.fillRect(cut-1,0,3,h);
    ctx.beginPath();ctx.arc(cut,h/2,20,0,Math.PI*2);ctx.fillStyle='#081929';ctx.fill();
    ctx.lineWidth=2;ctx.strokeStyle='#ffda75';ctx.stroke();
    ctx.font='24px sans-serif';ctx.textAlign='center';ctx.fillStyle='#ffda75';ctx.fillText('↔',cut,h/2+7);
  }else{
    draw(ctx,current,rightFrame,stacked?0:w+6,stacked?h+6:0,w,h,mode);
    if(stacked){
      for(const [id,y] of [[leftId,0],[current,h+6]]){
        ctx.fillStyle='#071425cc';ctx.fillRect(8,y+9,132,46);
        ctx.font='26px sans-serif';ctx.fillStyle='white';ctx.fillText(id==='ref'?'仿真参考':id,22,y+42);
      }
    }
  }
}
function preview(id,small){
  const selected=neighbours&&neighbourhood.has(id);
  load(id,selected).then(image=>{
    const ctx=small.getContext('2d');
    draw(ctx,id,image,0,0,320,180,zoom);
  }).catch(()=>{small.title='缺少画面 '+id});
}
function neighboursOf(id){
  const from=graph[id][0].filter(s=>ids.includes(s));
  const to=ids.filter(s=>graph[s][0].includes(id));
  const list=$('links');list.replaceChildren();
  for(const [title,items] of [['输入',from],['去向',to]]){
    if(!items.length)continue;
    list.append(' '+title+' ');
    for(const k of items)list.append(make(k,()=>select(k),short(k)));
  }
  if(id==='E5')list.append(' + 上一帧记忆');
}
function controls(){
  const [title,type,space,explanation]=rows[current],left=match(),index=ids.indexOf(current);
  const compatible=sameSpace(current)===sameSpace(left);
  $('desk').style.setProperty('--color',tone(current));
  $('lab').style.setProperty('--color',tone(current));
  $('right').textContent=current+'　'+title;$('rightType').textContent=status(current);
  $('left').value=pin;
  $('left').options[0].textContent='对照 · '+names[reference(current)];
  $('left').options[1].disabled=!neighbourhood.has(current);
  $('leftType').textContent=status(left,pin!=='method'&&neighbours);
  $('counter').textContent=String(index+1).padStart(2,'0')+' / '+ids.length;
  $('original').href='flow.html?channels=1#'+current;
  $('jump').href='flow.html';
  const mode=neighbours&&neighbourhood.has(current)?'邻域 3 × 3　·　':'';
  $('space').textContent=space+'　/　'+mode+type+(!compatible?'　·　两侧视角或布局不同':'');
  $('words').textContent=mode&&current==='A3'
    ?'把本格与周围八格的特征一起读成 2 × 2 个像素。和只读本格相比，车窗边线更清楚了吗？'
    :explanation;
  if(zoom==='wheel')$('words').textContent+=' 右鱼眼露出右前轮，目标机位露出左前轮。';
  $('near').disabled=pin==='method'||(!neighbourhood.has(left)&&!neighbourhood.has(current));
  $('near').textContent=pin==='method'?'单格和邻域':$('near').disabled?'无邻域读法':neighbours?'邻域 3 × 3　⇄':'只读本格　⇄';
  $('near').classList.toggle('on',neighbours&&!$('near').disabled);
  $('near').setAttribute('aria-pressed',neighbours);
  $('wipe').disabled=!compatible;
  $('wipe').textContent=wipe&&compatible?'并排观看':'滑动对照';
  $('wipe').classList.toggle('on',wipe&&compatible);
  $('pin').textContent=pin==='auto'?'固定到左边':'恢复自动对照';
  for(const b of $('roi').children){
    b.disabled=!hasSpatial(current);
    b.classList.toggle('on',b.dataset.zoom===(b.disabled?'all':zoom));
  }
  for(const b of document.querySelectorAll('[data-pair]'))b.classList.toggle('on',b.dataset.pair===left+','+current);
  Array.from($('progress').children).forEach((b,i)=>{
    b.classList.toggle('active',i===index);b.classList.toggle('past',i<index);
  });
  for(const b of $('groups').children)b.classList.toggle('on',b.dataset.key===current[0]);
  const prefix=current[0]+zoom+neighbours;
  if($('frames').dataset.prefix!==prefix){
    $('frames').dataset.prefix=prefix;$('frames').replaceChildren();
    for(const k of ids.filter(id=>id[0]===current[0])){
      const b=make('',()=>select(k),rows[k][0]);
      b.dataset.key=k;
      const t=document.createElement('canvas');t.width=320;t.height=180;preview(k,t);
      const code=document.createElement('small');code.textContent=k;
      const info=document.createElement('span');info.textContent=rows[k][0];b.append(t,code,info);
      $('frames').append(b);
    }
  }
  for(const b of $('frames').children)b.classList.toggle('on',b.dataset.key===current);
  for(const tray of [$('groups'),$('frames')]){
    const el=tray.querySelector('.on');
    if(el&&tray.scrollWidth>tray.clientWidth)tray.scrollLeft+=el.getBoundingClientRect().x-tray.getBoundingClientRect().x-(tray.clientWidth-el.offsetWidth)/2;
  }
  neighboursOf(current);
}
async function select(id,auto=false){
  if(!ids.includes(id))return;
  if(!auto)play(false);
  current=id;
  const turn=++revision;
  if(pin==='method'){
    if(!neighbourhood.has(id))pin='auto';
    else neighbours=true;
  }
  const hash='#'+(pin==='auto'?'':pin+'-')+id+(neighbours?'~9':'');
  if(location.hash!==hash)history.replaceState(null,'',hash);
  controls();
  try{
    const left=match();
    const [l,r]=await Promise.all([load(left,pin!=='method'&&neighbours),load(id,neighbours)]);
    if(turn!==revision)return;
    $('fault').hidden=true;
    leftId=left;leftFrame=l;rightFrame=r;paint();
  }catch(e){
    if(turn!==revision)return;
    $('fault').hidden=false;$('fault').textContent='未找到本地画面 '+e.message;play(false);
  }
}
function advance(d,auto=false){
  const index=ids.indexOf(current)+d;
  if(auto&&index===ids.length){play(false);return}
  select(ids[(index+ids.length)%ids.length],auto);
}
function play(on){
  clearInterval(clock);clock=null;
  if(on){
    select(current==='H2'?'A1':current,true);
    clock=setInterval(()=>advance(1,true),3950);
  }
  $('play').textContent=on?'Ⅱ 暂停':'▶ 播放';
}
$('left').append(option('自动对照','auto'),option('同一层 · 单格与邻域','method'),option('仿真参考 · 仅对照','ref'));
for(const id of ids){
  $('left').append(option(id+'  '+rows[id][0],id));
  const b=make('',()=>select(id),id+' '+rows[id][0]);b.setAttribute('aria-label',b.title);
  $('progress').append(b);
}
for(const [k,title] of sets){
  const b=make(k+'　'+title,()=>select(k+'1'));b.dataset.key=k;$('groups').append(b);
}
for(const b of document.querySelectorAll('[data-pair]')){
  b.onclick=()=>{const [l,r]=b.dataset.pair.split(',');pin=l;wipe=false;select(r)};
}
for(const b of $('roi').children)b.onclick=()=>{zoom=b.dataset.zoom;select(current)};
$('left').onchange=e=>{pin=e.target.value;select(current)};
$('pin').onclick=()=>{pin=pin==='auto'?current:'auto';select(current)};
$('near').onclick=()=>{neighbours=!neighbours;select(current)};
$('wipe').onclick=()=>{wipe=!wipe;select(current)};
$('cut').oninput=paint;
$('fit').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('desk').requestFullscreen();
$('guide').onclick=()=>{play(false);$('how').showModal()};
$('dismiss').onclick=()=>$('how').close();
$('prev').onclick=()=>advance(-1);$('next').onclick=()=>advance(1);
$('play').onclick=()=>play(!clock);
window.onkeydown=e=>{
  if(e.altKey||e.metaKey||e.ctrlKey||$('how').open||['SELECT','INPUT'].includes(e.target.tagName))return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();advance(e.key==='ArrowLeft'?-1:1)}
  if(e.key===' '){e.preventDefault();play(!clock)}
};
document.onvisibilitychange=()=>{if(document.hidden)play(false)};
window.onresize=paint;document.onfullscreenchange=paint;
function fromHash(){
  neighbours=location.hash.endsWith('~9');
  const parts=location.hash.slice(1).split('~')[0].split('-');
  const id=parts.pop(),left=parts[0];
  pin=left==='ref'||left==='method'||ids.includes(left)?left:'auto';
  select(ids.includes(id)?id:'A3');
}
window.onhashchange=fromHash;
fromHash();
})();
