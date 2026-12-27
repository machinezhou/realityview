// Contact sheet and annotated playback of ONE frozen frame. No model or network calls.
// NODE_PATH=... node white/diagnostics/export_layers.cjs runs/<fresh-directory>
'use strict';
const fs=require('node:fs');
const {resolve,join}=require('node:path');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {createCanvas,loadImage}=require('@napi-rs/canvas');
const dir=resolve('docs/design/architecture');
for(const file of ['tensors/sample.js','optics.js','readout.js'])require(join(dir,file));
const {rows,ids,reference,sets,tone}=Readout;
const frames={};
const C='#64e1da',W='#f3f6fc',Y='#ffda86',D='#adbed6',V='#bfadff';
const bg='#07111e';
const isFish=k=>rows[k]?.[2]==='鱼眼';
function text(c,str,x,y,size,color=W,align='left',bold=false){
  c.font=(bold?'600 ':'400 ')+size+'px "Noto Sans CJK SC","Noto Sans CJK JP",sans-serif';
  c.textBaseline='middle';c.textAlign=align;c.fillStyle=color;c.fillText(str,x,y);
}
function image(c,key,x,y,w,h,full=false){
  const f=frames[key],id=key.replace(/n$/,'');
  c.save();c.fillStyle='#050b14';c.fillRect(x,y,w,h);
  if(full||['B1','A5','A6'].includes(id)){
    const ratio=id==='A5'?w/h:f.width/f.height;
    const u=Math.min(w,h*ratio),v=u/ratio;
    c.imageSmoothingEnabled=id!=='A6';c.drawImage(f,x+(w-u)/2,y+(h-v)/2,u,v);
  }else{
    const fish=isFish(id);
    const [a,b,r]=fish?[300,262,240]:[742,350,480];
    const u=f.width/(fish?640:1280),v=f.height/(fish?640:720);
    c.imageSmoothingEnabled=u*r>w/3;
    c.drawImage(f,u*a,v*b,u*r,v*r*9/16,x,y,w,h);
  }
  c.strokeStyle='#32415a';c.lineWidth=1;c.strokeRect(x,y,w,h);c.restore();
}
async function assets(){
  const source={A1:'fish3',A2:'fish3',H1:'result',H2:'result',ref:'reference'};
  for(const key of [...ids,'ref','G3n','G4n','A3n','A4n']){
    if(key==='B1'){
      const top=createCanvas(960,540);Optics.paint(top.getContext('2d'),{},'actors',0,0,960,540);
      frames[key]=top;
    }else frames[key]=await loadImage(join(dir,source[key]?'tensors':'readout',(source[key]||key.replace('B3','B2'))+'.webp'));
  }
}
function poster(out){
  const card=createCanvas(1440,850),c=card.getContext('2d');
  c.fillStyle=bg;c.fillRect(0,0,1440,850);
  text(c,'REALITYVIEW     /     CARLA     /     056',42,43,18,C);
  text(c,'同一辆车，哪一步还看得见轮圈？',40,100,41,W,'left',true);
  text(c,'补训 M    ·    冻结回放',1399,99,22,D,'right');
  const items=[['A1','右鱼眼原图',C],['A3n','细网格估计',Y],['A4n','粗网格估计',Y],
               ['G3n','加入细节后估计',Y],['G4n','融合后估计',Y],['H2','模型原始输出',C]];
  for(const [i,[key,desc,col]] of items.entries()){
    const x=40+(i%3)*460,y=149+Math.floor(i/3)*316;
    text(c,key.slice(0,2),x,y+12,23,col,'left',true);
    text(c,desc,x+57,y+12,23,W);image(c,key,x,y+41,440,247.5);
  }
  text(c,'上排为右鱼眼，下排为第三人称。估计图使用周围 3 × 3 格，读不出某个细节仍不足以证明它已丢失。',40,805,22,D);
  fs.writeFileSync(join(out,'wheel.png'),card.toBuffer('image/png'));
}
function draw(c,i,portion){
  const k=ids[i],left=reference(k),[title,type,space,note]=rows[k];
  const letter=k[0],code=sets.find(([a])=>a===letter)[1],color=tone(k);
  const full=['A5','A6','B1'].includes(k);
  c.fillStyle=bg;c.fillRect(0,0,1920,1080);
  text(c,'REALITYVIEW    /    CARLA    /    056',68,56,22,C);
  text(c,'单帧逐层读图     ·     按编号浏览，各分支的实际连接见全景图',1850,56,21,D,'right');
  text(c,k+'     '+title,66,139,54,W,'left',true);
  text(c,code+'   /   '+space+'   /   '+type,1852,139,29,color,'right');
  text(c,Readout.names[left],68,224,28,C);
  text(c,'当前环节    ·    '+type,978,224,28,color);
  image(c,left,66,258,878,494,full);image(c,k,976,258,878,494,full);
  const parts=[];
  let line='';
  for(const char of note){
    if(line.length>=46&&'，。；、'.indexOf(char)===-1){parts.push(line);line=''}
    line+=char;
  }
  if(line)parts.push(line);
  for(const [j,part] of parts.entries())text(c,part,960,parts.length>1?815+j*51:838,34,W,'center');
  for(let n=0;n<44;n++){
    const x=66+n*40.8;
    c.fillStyle=n<i?'#365a68':'#1c2b41';c.fillRect(x,951,36,6);
    if(i===n){c.fillStyle=color;c.fillRect(x,947,36*portion,14)}
  }
  text(c,'估计图只读取本格。原图、几何着色与取样示意各有不同含义，不能把每一幅都当作网络生成的照片。',66,1013,22,D);
  text(c,String(i+1).padStart(2,'0')+'  /  44',1850,1013,23,color,'right');
}
async function main(out){
  if(!/^runs\/[a-zA-Z0-9_-]+$/.test(out))throw Error('Choose a new runs/ directory');
  fs.mkdirSync(out);await assets();poster(out);
  const canvas=createCanvas(1920,1080),c=canvas.getContext('2d');
  const duration=4,rate=12,meta=join(out,'chapters.txt');
  const line=';FFMETADATA1\ntitle=还能看见车轮吗？ · RealityView 逐层读图\n';
  fs.writeFileSync(meta,line+sets.map(([k,name],i)=>{
    const a=duration*6*i,b=Math.min(a+duration*6,duration*44);
    return '[CHAPTER]\nTIMEBASE=1/1000\nSTART='+a*1000+'\nEND='+b*1000+'\ntitle='+k+' '+name+'\n';
  }).join(''));
  const ff=spawn('ffmpeg',['-nostdin','-v','error','-n','-f','rawvideo','-pixel_format','rgba',
    '-video_size','1920x1080','-framerate',String(rate),'-i','-','-f','ffmetadata','-i',meta,
    '-map_metadata','1','-map_chapters','1','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p',
    '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264',
    '-threads','6','-crf','14','-preset','fast','-movflags','+faststart',join(out,'layers.mp4')],
    {stdio:['pipe','inherit','inherit']});
  const done=once(ff,'close');
  try{
    for(const i of ids.keys()){
      for(let n=0;n<duration*rate;n++){
        draw(c,i,(n+1)/(duration*rate));
        if(!ff.stdin.write(canvas.data()))await once(ff.stdin,'drain');
      }
    }
  }finally{ff.stdin.end()}
  if((await done)[0]!==0)throw Error('Failed to render playback');
}
main(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1});
