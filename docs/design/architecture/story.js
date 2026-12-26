// One clock for the interactive player, frame export, and precise seeking.
// All pictures and numbers are read from the same frozen replay.
(function(root){
'use strict';
const {paint,data}=Optics;
const [wheel,,,p]=data.trace.points;
const [,,u,v]=p.source,[tx,ty]=p.xy;
const chapters=[
 [0,'一滴蓝','A1'],[12,'拆开像素','A2'],[28,'提取特征','A3'],[43,'换个视角','C2'],
 [62,'十七个选择','C6'],[80,'上一帧','F2'],[97,'铺回像素','G5'],[119,'揭开答案','H2']
];
const end=144,pi=Math.PI,tau=pi*2;
const WHITE='#f2f5ff',DULL='#96afc9',AZ='#64def6',TEAL='#55e6c1',GOLD='#ffda79',VIO='#c2a0ff',
      BLUE='#4b9fff',RED='#ff7879',INK='#08101e',RGB=[RED,'#66e59e',BLUE];
const cameras=['前','后','左','右'];
let c,images,time;
const clamp=x=>Math.max(0,Math.min(1,x));
const mix=(a,b,t)=>a+(b-a)*t;
const smooth=x=>clamp(x)**2*(3-2*clamp(x));
const between=(t,a,b)=>smooth((t-a)/(b-a));
const percent=x=>(100*x).toFixed(1)+'%';
const rgb=a=>'rgb('+a.join(',')+')';
const alpha=(a,fn)=>{if(a<=0)return;c.save();c.globalAlpha*=clamp(a);fn();c.restore()};
function text(str,x,y,size=28,col=WHITE,align='center',kind='sans',weight=400){
  c.save();
  const font={sans:'"Noto Sans CJK SC","Noto Sans CJK JP","Microsoft YaHei",sans-serif',
    serif:'"Noto Serif CJK SC","Noto Serif CJK JP","Songti SC",serif',
    mono:'"DejaVu Sans Mono",monospace'}[kind];
  c.font=weight+' '+size+'px '+font;c.textAlign=align;c.textBaseline='middle';
  c.fillStyle=col;c.fillText(str,x,y);c.restore();
}
const num=(s,x,y,size=24,col=DULL,align='center')=>text(s,x,y,size,col,align,'mono');
function point(x,y,r,col){
  if(r<=0)return;
  c.fillStyle=col;c.beginPath();c.arc(x,y,r,0,tau);c.fill();
}
function ring(x,y,r,col,w=1,a=0,b=tau){
  c.strokeStyle=col;c.lineWidth=w;c.beginPath();c.arc(x,y,r,a,b);c.stroke();
}
function path(points,col,w=1,dash=[]){
  c.beginPath();c.moveTo(...points[0]);
  for(const q of points.slice(1))c.lineTo(...q);
  c.strokeStyle=col;c.lineWidth=w;c.setLineDash(dash);c.stroke();c.setLineDash([]);
}
function halo(x,y,r,col,amount=.26){
  alpha(amount,()=>{
    const g=c.createRadialGradient(x,y,0,x,y,r);
    g.addColorStop(0,col);g.addColorStop(1,col+'00');
    c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2);
  });
}
function star(x,y,col=GOLD,r=6){
  halo(x,y,r*4.5,col,.43);point(x,y,r,col);point(x,y,r*.45,'#ffffef');
}
function locate(x,y,r=20,col=GOLD){
  star(x,y,col,5);ring(x,y,r,col,2.7);
  alpha(.6,()=>ring(x,y,r+7+4*Math.sin(time*3),col,1.2));
  for(const [a,b] of [[1,0],[0,1],[-1,0],[0,-1]])
    path([[x+a*(r-5),y+b*(r-5)],[x+a*(r+9),y+b*(r+9)]],col,2);
}
function cable(x,y,u,v,col,phase=0,width=2,bend=0){
  const m=(x+u)/2+bend;
  c.strokeStyle=col+'87';c.lineWidth=width;c.beginPath();
  c.moveTo(x,y);c.bezierCurveTo(m,y,m,v,u,v);c.stroke();
  for(let j=0;j<2;j++){
    const t=(time*.46+j*.5+phase)%1,s=1-t;
    const X=x*s*s*s+3*m*t*s+u*t*t*t,Y=mix(y,v,smooth(t));
    point(X,Y,width*2.9,col+'42');point(X,Y,width*1.45,col);
  }
}
function box(x,y,w,h,col,width=1){
  c.strokeStyle=col;c.lineWidth=width;c.strokeRect(x,y,w,h);
}
function title(a,b){
  text(a,88,124,48,WHITE,'left','serif',600);
  if(b)text(b,1513,126,23,DULL,'right');
}
function caption(str){
  path([[704,779],[896,779]],'#3f586f',1.5);
  point(800,779,4,GOLD);
  text(str,800,831,32,WHITE,'center','sans',500);
}
function texture(key,x,y,w,h,angle=0,border=AZ){
  c.save();c.translate(x,y);c.transform(1,-angle,0,1,0,0);
  c.fillStyle=INK;c.fillRect(-w/2,-h/2,w,h);
  paint(c,images,key,-w/2,-h/2,w,h);
  box(-w/2,-h/2,w,h,border+'ac',1.7);c.restore();
}
function disk(n,x,y,r,bright=1){
  alpha(bright,()=>{
    c.save();c.beginPath();c.arc(x,y,r,0,tau);c.clip();
    paint(c,images,'fish'+n,x-r,y-r,r*2,r*2);c.restore();
    ring(x,y,r,'#bce4fa88',1.7);ring(x,y,r+6,'#7195b248',1.4);
  });
}
function bars(arr,x,y,w,h,col=TEAL){
  const a=w/arr.length,peak=Math.max(.001,...arr.map(Math.abs));
  path([[x,y],[x+w,y]],'#4b647a',1);
  arr.forEach((v,i)=>{
    c.fillStyle=v<0?VIO:col;c.fillRect(x+i*a,y,a*.73,-h*v/peak);
  });
}
function backdrop(){
  c.fillStyle='#050b16';c.fillRect(0,0,1600,900);
  halo(415,360,845,'#104165',.32);
  halo(1210,420,745,'#322066',.21);
  for(let i=0;i<146;i++){
    const x=(i*433.14+25)%1600,y=(i*i*35.7+97)%900;
    point(x,y,.65+(i%4)*.19,i%3?'#89bbe431':'#89bbe44c');
  }
}
function header(index){
  num('REALITYVIEW',88,49,19,AZ,'left');
  path([[242,49],[287,49]],'#5c8099',1);
  text('CARLA   /   开发片 056',306,49,18,DULL,'left');
  num('0'+(index+1)+'  /  08',1510,49,19,DULL,'right');
  for(let i=0;i<8;i++)point(1170+i*24,49,i===index?5:3.1,i===index?GOLD:i<index?TEAL:'#39516b');
}
function intro(t){
  const move=between(t,6,11.8),out=1-between(t,5.2,8.3);
  const cx=mix(1124,442,move),cy=mix(415,454,move),r=mix(269+Math.sin(t*.55)*5,271,move);
  halo(cx,cy,535,AZ,.19);
  alpha(out,()=>{
    c.save();c.translate(cx,cy);c.rotate(-.47);
    for(let j=0;j<6;j++){
      const a=380+j*30,b=166+j*23;
      c.beginPath();c.ellipse(0,0,a,b,0,0,tau);
      c.strokeStyle=j===2?'#73d7ee9f':'#82cff145';c.lineWidth=j===2?2:1;c.stroke();
      for(let k=0;k<8;k++){
        const th=t*.22+j*1.71+k*pi/4;
        const x=a*Math.cos(th),y=b*Math.sin(th);
        point(x,y,1.7+(k%3),k%3?'#a9e6ff9d':GOLD);
      }
    }
    c.restore();
    for(let i=0;i<3;i++){
      const [x,y,z]=[[844,194,73],[1464,240,59],[810,620,65]][i];
      disk(i,x+8*Math.sin(t*.57+i),y+10*Math.cos(t*.63+i),z,.92);
    }
    const x=100;
    text('一滴',x,314,117,WHITE,'left','serif',600);
    text('蓝',x+247,314,125,AZ,'left','serif',700);
    text('，',x+386,315,115,WHITE,'left','serif',600);
    text('去了哪里？',x,480,113,WHITE,'left','serif',600);
    path([[109,595],[192,595]],GOLD,3);
    text('从一颗像素，看懂神经渲染',218,595,28,DULL,'left');
  });
  disk(3,cx,cy,r);
  const px=cx+(u+.5-320)*r/320,py=cy+(v+.5-320)*r/320;
  locate(px,py,14);
  alpha(between(t,6.5,9),()=>{
    title('跟住右镜头里的一小点','四路同步  ·  每路 640 × 640');
    cable(px+23,py,936,449,GOLD);
    const a=between(t,7,11),side=mix(322,456,a);
    const size=140-112*a,sc=side/size;
    c.save();c.imageSmoothingEnabled=size>78;
    c.drawImage(images.fish3,u+.5-size/2,v+.5-size/2,size,size,1150-side/2,449-side/2,side,side);
    c.restore();box(1150-side/2,449-side/2,side,side,GOLD,2);
    box(1150-sc/2,449-sc/2,sc,sc,GOLD,3);
    num('('+u+', '+v+')',1150,716,24,GOLD);
  });
  caption(t<6?'车身四周只有鱼眼镜头。谁在车后上方拍摄？':'先在右镜头里挑一颗蓝色像素，看它会去哪里。');
}
function pixels(t){
  const open=between(t,.3,4.3),tiles=between(t,4,7),pack=between(t,5.6,8.6);
  title('把照片放得足够大','右鱼眼  ·  像素坐标 (392, 306)');
  const x=376,y=441,z=28;
  // A 19x19 neighbourhood expands without interpolation. Keep the centre sample fixed.
  for(let j=-9;j<=9;j++)for(let i=-9;i<=9;i++){
    const center=i>=0&&i<2&&j>=0&&j<2;
    if(center&&tiles>=1)continue;
    const s=z-2.5*open;
    c.fillStyle=rgb(p.patch[j+9][i+9]);
    c.fillRect(x+z*i-s/2,y+z*j-s/2,s,s);
    if(!center&&tiles>0){
      c.fillStyle='rgba(3,10,26,'+(.8*tiles)+')';c.fillRect(x+z*i-14,y+z*j-14,28,28);
    }
  }
  for(let k=0;k<4;k++){
    const i=k%2,j=k>>1,ax=mix(x+i*z,304+i*144,tiles),ay=mix(y+j*z,373+j*144,tiles),s=mix(z,132,tiles);
    const vals=p.patch[9+j][9+i];
    c.fillStyle=rgb(vals);c.fillRect(ax-s/2,ay-s/2,s,s);
    if(!k)box(ax-s/2,ay-s/2,s,s,GOLD,4);
    alpha(tiles,()=>num(''+(k+1),ax,ay,37,k?WHITE:GOLD));
    for(let ch=0;ch<3;ch++){
      const endX=1020+ch*163,endY=292+k*103;
      const progress=k?between(t,7.5+k*.6,9.25+k*.6):between(t,.25+ch*.18,2.3+ch*.18);
      const dy=k?endY:mix(313+ch*135,endY,pack);
      const dx=mix(k?endX:1133,endX,pack);
      alpha(k?between(progress,.7,1):progress,()=>{
        const sx=mix(ax+s/2,dx,progress);
        const sy=mix(ay,dy,progress);
        alpha((k?.34:1)*(1-pack*.45),()=>cable(ax+s/2,ay+ch*5,sx-47,sy,RGB[ch],k*.14,1.7));
        point(sx,sy,45,INK);ring(sx,sy,43,RGB[ch],2.5);num(''+vals[ch],sx,sy,28,RGB[ch]);
      });
    }
  }
  alpha(1-between(t,5,6.5),()=>{
    for(let ch=0;ch<3;ch++)text(['红','绿','蓝'][ch],1240,313+ch*135,32,RGB[ch]);
    text('三种亮度',1154,205,29,WHITE);
  });
  alpha(pack,()=>{
    for(let ch=0;ch<3;ch++)text(['红','绿','蓝'][ch],1020+ch*163,204,27,RGB[ch]);
    text('4 颗像素 × 3 种颜色',1183,695,30,WHITE);
    text('2 × 2',375,660,26,GOLD);
  });
  caption(t<5?'每颗像素都能写成三个数。这一颗的蓝色分量最大。':
    t<10?'再带上右边、下面和右下角的邻居。':'四颗像素，一共十二个数。缩放数值后，把它们排进同一格。');
}
function encoding(t){
  title('从颜色里，读出周围的变化','卷积  ·  下方波形是特征值，图中颜色为伪彩');
  const rise=between(t,.1,3),arrive=between(t,4,8),late=between(t,8,11);
  const y=437;
  const list=[['surround.encoder.0',282,355,'12 个数','320 × 320'],
    ['surround.encoder.1.2',805,358,'40 个特征','320 × 320'],
    ['surround.encoder.3.2',1325,282,'48 个特征','160 × 160']];
  for(const [i,[key,x,w,cap,res]] of list.entries()){
    const show=[1,rise,arrive][i];
    alpha(show,()=>{
      if(i){
        const prev=list[i-1];
        for(let k=0;k<6;k++)cable(prev[1]+prev[2]/2,y-91+k*26,x-w/2-8,y-55+k*24,i===1?TEAL:VIO,k*.11,1.4);
      }
      const W=w*.92,h=W*.9;
      for(let z=4;z>=0;z--){
        const a=(z*9)*(1+Math.sin(t*.7+i)*.14);
        if(z){
          c.save();c.translate(x-a,y-a);c.transform(1,-.14,0,1,0,0);c.fillStyle='#0f2034';c.fillRect(-W/2,-h/2,W,h);
          box(-W/2,-h/2,W,h,i===2?'#ab83ed96':'#68d8e490',1.2);c.restore();
        }else texture(key,x,y,W,h,.14,i===2?VIO:TEAL);
      }
      text(cap,x,202,31,i===2?VIO:TEAL);
      num(res,x,643,23,WHITE);
      bars([p.packed,p.high,p.low][i],x-130,706,260,36);
    });
  }
  const sx=282-102+203*((t*.28)%1),sy=y+29-(sx-282)*.14;
  alpha(1-late,()=>{
    box(sx-42,sy-42,84,84,GOLD,2.5);
    for(const j of [-14,14]){
      path([[sx+j,sy-42],[sx+j,sy+42]],GOLD,1.5);
      path([[sx-42,sy+j],[sx+42,sy+j]],GOLD,1.5);
    }
    num('3 × 3',sx,sy-66,21,GOLD);
  });
  alpha(late,()=>{
    for(const [i,x] of [805,1325].entries()){
      const pos=x+(u-319.5)/640*(i?259:329);
      locate(pos,y+(v-319.5)/640*(i?233:296)-(pos-x)*.14,15,i?VIO:GOLD);
    }
  });
  caption(t<4.8?'让一个小窗口扫过画面，每次读周围九格里的数。':
      t<9.3?'同一块蓝色挨着玻璃还是天空，周围的变化也能留下线索。':'细网格留给后面补细节，粗网格先去帮忙寻找对应位置。');
}
function poly(pts,fill,stroke,width=1){
  c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.closePath();
  c.fillStyle=fill;c.fill();c.strokeStyle=stroke;c.lineWidth=width;c.stroke();
}
// An oblique view of the recorded vehicle boxes. The gold ray uses the actual
// camera model and axial depth. Body panels are schematic.
function model(t){
  const a=.59+.21*Math.sin(.42*t),sn=Math.sin(a),cs=Math.cos(a);
  const screen=([x,y,z])=>[785+53*(sn*x-cs*y),512-18*(cs*x+sn*y)-50*z];
  for(let i=-12;i<=12;i++){
    const col=i===0?'#365170':'#1b3249';
    path([screen([i,-11,0]),screen([i,10,0])],col);
    path([screen([-13,i,0]),screen([13,i,0])],col);
  }
  for(const i of [-3.6,3.6]){
    for(let j=-11;j<11;j+=3)path([screen([j,i,.01]),screen([j+1.8,i,.01])],'#82a9c691',2.5);
  }
  const cars=data.actors.map((a,i)=>[i,a]).sort((a,b)=>screen([...a[1][0],0])[1]-screen([...b[1][0],0])[1]);
  for(const [i,[[x,y],[l,w],R]] of cars){
    const pos=(s,b,h)=>screen([x+l*s*R[0][0]+w*b*R[0][1],y+l*s*R[1][0]+w*b*R[1][1],h]);
    const C=[WHITE,'#699baa',AZ][i]||DULL;
    const shape=[[-.5,.22],[-.5,.86],[-.33,1],[-.2,1.47],[.17,1.47],[.33,.97],[.49,.87],[.5,.22]];
    const side=sn*R[1][0]-cs*R[1][1];
    const near=side<0?-.5:.5,far=-near;
    const face=(s,b)=>pos(s,b,0);
    poly([face(-.51,.54),face(.51,.54),face(.51,-.54),face(-.51,-.54)],'#020916cc','#18293b');
    const outline=b=>shape.map(([s,h])=>pos(s,b,h));
    const n=outline(near),f=outline(far);
    poly(f,'#142238',C);
    for(let j=0;j<7;j++){
      const col=j===2||j===4?'#14283b':j===3?C+'93':C+'56';
      poly([n[j],f[j],f[j+1],n[j+1]],col,C,1.6);
    }
    poly(n,i===2?'#12507e':'#29455b',C,2);
    poly([pos(-.29,near,1),pos(-.19,near,1.38),pos(.15,near,1.38),pos(.28,near,1)],'#091827',C);
    path([pos(-.04,near,1),pos(-.04,near,1.38)],C,2);
    for(const k of [-.32,.32]){
      for(const r of [.335,.184,.075]){
        const pts=Array.from({length:32},(_,j)=>pos(k+r/l*Math.cos(j*pi/16),near,.34+r*Math.sin(j*pi/16)));
        poly(pts,r===.335?'#060e1a':r===.184?'#2e4359':C,C,1.5);
      }
    }
    if(i<2)text(i?'周车':'自车',...pos(0,0,2.12),23,C);
  }
  const focal=640/Math.tan(55*pi/180),pitch=21*pi/180;
  const ray=(x,y,d)=>{
    const down=(y+.5-360)/focal;
    return screen([-8+d*(Math.cos(pitch)-down*Math.sin(pitch)),d*(640-x-.5)/focal,
      6+d*(-Math.sin(pitch)-down*Math.cos(pitch))]);
  };
  const eye=screen([-8,0,6]),target=ray(tx,ty,p.depth);
  for(const [x,y] of [[0,0],[1279,0],[1279,719],[0,719]])path([eye,ray(x,y,2)],'#7edce399',1.7);
  poly([[0,0],[1279,0],[1279,719],[0,719]].map(([x,y])=>ray(x,y,2)),'#8ff3fa16','#8deaf08a',1.4);
  star(...eye,WHITE,7);text('虚拟相机',eye[0]-18,eye[1]-44,27,WHITE,'right');
  const s=between(t,1.7,4.3);
  path([eye,[mix(eye[0],target[0],s),mix(eye[1],target[1],s)]],GOLD,2.5);
  alpha(s,()=>{locate(...target,16);text('目标格',target[0]+39,target[1]+32,25,GOLD,'left')});
}
function geometry(t){
  const spread=between(t,5.3,7.8),slide=between(t,10.5,12.8);
  alpha(1-spread,()=>{
    c.save();c.beginPath();c.rect(0,175,1600,580);c.clip();model(t);c.restore();
  });
  alpha(spread,()=>{
    const rows=[['depth','距离'],['normal','朝向'],['class','类别'],['instance','物体编号'],['flow','回到上一帧的位移'],['attributes','覆盖率']];
    for(let k=5;k>=0;k--){
      const [key,desc]=rows[k],i=k%3,j=Math.floor(k/3);
      const x=mix(800,315+488*i,spread),y=mix(437,295+280*j,spread);
      alpha(k?1-slide:1,()=>{
        const w=mix(376,640,k?0:slide),X=mix(x,425,slide),Y=mix(y,423,slide);
        texture(key,X,Y,w,w*9/16,0,AZ);
        text(desc,X,Y+w*9/32+32,26,AZ);
      });
    }
  });
  alpha(slide,()=>{
    const X=105+(tx+.5)/2,Y=243+(ty+.5)/2;
    const U=1172+(u+.5-320)*.78,V=436+(v+.5-320)*.78;
    disk(3,1172,436,249);
    const s=between(t,12.8,16.4);
    locate(X,Y,17);num('d = '+p.depth.toFixed(2)+' m',X,672,26,GOLD);
    const pts=[];
    for(let k=0;k<=100;k++){
      const a=s*k/100;
      pts.push([mix(X,U,a),mix(Y,V,a)-145*4*a*(1-a)]);
    }
    path(pts,GOLD,2.7);star(...pts.at(-1),GOLD,6);
    alpha(s,()=>locate(U,V,18));
    text('右鱼眼',1172,719,26,AZ);
  });
  title(t<11?'换到车后上方看一眼':'从新画面出发，回头找颜色',t<6?'相机与车辆示意  ·  车后 8 m，高 6 m':t<11?'白模的六种记录  ·  各取一个分量':'白模轴深 + 镜头标定 + 学到的偏移');
  caption(t<5.9?'先把路和车摆好。虚拟相机只知道形状和方位。':
    t<11.1?'同一处表面有距离、朝向和编号。它还没有车漆的颜色。':
    '选中新画面的一格，沿着它的视线，回到鱼眼里找线索。');
}
function votes(t){
  title('四个镜头，各试四次','实测权重  ·  目标格 (996, 460)');
  const y0=257,x0=380;
  const values=p.weights.flat(),empty=1-values.reduce((a,b)=>a+b);
  const reveal=between(t,5.3,9),roll=between(t,8,11.5);
  for(let i=0;i<4;i++){
    const y=y0+i*124;
    disk(i,146,y,47);text(cameras[i],237,y,27,WHITE);
    path([[283,y],[877,y]],'#304058',1.4);
    for(let j=0;j<4;j++){
      const x=x0+j*148,valid=p.valid[i][j],w=p.weights[i][j],isBest=i===3&&j===0;
      const col=isBest?GOLD:i===1?VIO:AZ;
      if(!i)text(['表面 ①','表面 ②','较近 ③','较近 ④'][j],x,189,21,DULL);
      alpha(between(t,.07*(4*i+j),.07*(4*i+j)+1.2),()=>{
        point(x,y,42,INK);ring(x,y,42,'#325069',1.6);
        const k=between(t,2.6,4.8);
        if(!valid){
          alpha(1-k,()=>point(x,y,10,AZ));
          alpha(k,()=>{
            path([[x-10,y-10],[x+10,y+10]],'#68829b',2.4);
            path([[x-10,y+10],[x+10,y-10]],'#68829b',2.4);
          });
        }else{
          point(x,y,8+(Math.sqrt(w)*44)*reveal,col);
          alpha(reveal,()=>{
            ring(x,y,45,col,4,-pi/2,-pi/2+w*tau);
            num(percent(w),x,y+62,20,col);
          });
        }
      });
    }
  }
  alpha(1-roll,()=>{
    disk(3,1233,432,232);
    for(const [j,[a,b]] of p.samples[3].entries()){
      const x=1233+(a-319.5)*.725,y=432+(b-319.5)*.725;
      alpha(between(t,j*.67,j*.67+1),()=>{ring(x,y,8+5*(j%2),j<2?GOLD:TEAL,2.7);point(x,y,3,WHITE)});
    }
    text('右镜头的四个落点',1233,721,26,AZ);
  });
  alpha(roll,()=>{
    const sums=p.weights.map(a=>a.reduce((x,y)=>x+y));
    const vals=[sums[3],sums[1],empty],cols=[AZ,VIO,DULL];
    let a=-pi/2;
    for(const [i,w] of vals.entries()){
      const b=a+w*tau;
      ring(1235,404,151,cols[i],29,a+.014,b-.014);
      a=b;
    }
    text('右镜头合计',1235,368,26,WHITE);
    num(percent(vals[0]),1235,433,53,AZ);
    for(let i=0;i<3;i++){
      const x=1037+i*197;
      point(x-41,636,7,cols[i]);text(['右路','后路','空槽'][i],x+7,636,23,WHITE);
      num(percent(vals[i]),x,682,26,cols[i]);
    }
  });
  caption(t<5?'沿视线试几个深度。落在镜头背后或圆盘外的，先划掉。':
    t<9?'在落点附近取出特征，给候选打分。圆越大，权重越高。':
    t<13?'再加一个空槽，允许模型少用一点眼前的线索。':
    '亮黄这一项占 '+percent(p.weights[3][0])+'。它正好落在开头那颗蓝色像素附近。');
}
function memory(t){
  const fade=between(t,9.7,11.1),warp=between(t,2.5,5.1);
  title(t<10.5?'上一帧，藏在这里':'缩小看全局，放大补细节',
    t<10.5?'历史只从过去传来  ·  显示第 0 通道':'多尺度特征  ·  颜色为伪彩');
  alpha(1-fade,()=>{
    const X=308,Y=298,W=418,H=W*9/16;
    alpha(1-warp,()=>texture('previous',X,Y,W,H,0,VIO));
    alpha(warp,()=>texture('warp',X,Y,W,H,0,VIO));
    const current=[X-W/2+(tx+.5)/1280*W,Y-H/2+(ty+.5)/720*H];
    const prev=current.map((a,i)=>a+p.backward[i]/1280*W);
    locate(mix(prev[0],current[0],warp),mix(prev[1],current[1],warp),11);
    text(t<4?'上一帧的记忆':'对齐后的记忆',X,452,26,VIO);
    alpha(between(t,1.2,3),()=>{
      texture('fuse.2',X,611,357,201,0,TEAL);text('眼前的线索',X,747,25,TEAL);
    });
    for(let i=0;i<7;i++){
      const a=p.update[i];
      alpha(between(t,3.5+i*.2,5.3+i*.2),()=>{
        cable(520,272+i*12,780,251+i*62,VIO,i*.11,1+2*a);
        cable(491,563+i*12,780,251+i*62,TEAL,i*.08,1+2*(1-a));
        const x=787,y=251+i*62;
        c.fillStyle=VIO;c.fillRect(x,y-8,119*a,16);
        c.fillStyle=TEAL;c.fillRect(x+119*a,y-8,119*(1-a),16);
        cable(910,y,1071,352+i*19,GOLD,i*.12,1.6);
      });
    }
    alpha(between(t,5.7,7.7),()=>{
      text('七个通道的保留门',840,696,23,WHITE);
      texture('state',1280,409,410,231,0,GOLD);text('这一次的记忆',1280,568,27,GOLD);
      bars(p.memory,1116,666,318,48,GOLD);
    });
  });
  alpha(fade,()=>{
    const xs=[187,486,793,1100,1398],ys=[376,498,570,498,376],ws=[261,210,153,210,261];
    const names=['fuse.2','middle.1','deep.2','up16.2','up8.2'];
    const sizes=['160 × 90','80 × 45','40 × 23','80 × 45','160 × 90'];
    for(let i=1;i<5;i++)cable(xs[i-1]+ws[i-1]*.5,ys[i-1],xs[i]-ws[i]*.5,ys[i],TEAL,i*.13);
    cable(187,282,1398,282,VIO,0,2.8);
    cable(486,410,1100,410,AZ,0,2.2);
    for(let i=0;i<5;i++){
      const w=ws[i];
      texture(names[i],xs[i],ys[i],w,w*9/16,.12,i>=3?GOLD:TEAL);
      num(sizes[i],xs[i],ys[i]+w*.32+41,22,WHITE);
    }
    text('把先前保留的特征接回来',785,242,24,VIO);
    alpha(between(t,12.4,14.8),()=>{
      texture('detail',984,185,136,77,0,GOLD);
      cable(1054,185,1380,291,GOLD,.27,2.7);
      text('细节',1120,157,22,GOLD);
      num('× '+p.gate.toFixed(3),1262,187,23,GOLD);
    });
  });
  caption(t<4.6?'自车在动。用白模给出的位移，找回这一格上一帧的记忆。':
    t<10.6?'每条通道单独决定，留多少旧记忆，接纳多少新内容。':
    t<13.5?'小图能看更大的范围。放大时，再把先前保留的特征接回来。':
    '细网格也回来了。这个位置的细节，先乘以 '+p.gate.toFixed(3)+' 再混入。');
}
function shuffle(t){
  const second=between(t,6.8,7.8),finish=between(t,12.5,14.3);
  const values=t<7.3?p.first:p.second;
  const cycle=t<7.3?t:t-7.3;
  title(t<13.5?'把藏在通道里的数铺回去':'现在，才轮到颜色',t<13.5?
    '像素重排 × 2  ·  跟踪第一组四个特征值':'最后一层卷积  ·  映射到 0 至 1  ·  转成 8 位亮度');
  alpha((1-finish)*(1-Math.sin(second*pi)),()=>{
    const a=between(cycle,1.6,4.6);
    const colors=[GOLD,TEAL,VIO,AZ];
    const left=second<.5?'up4.1':'bodyAdd',right=second<.5?'rgb.up.1':'rgb.out.1';
    texture(left,248,437,355,200,.1,VIO);
    num(second<.5?'320 × 180':'640 × 360',248,602,25,WHITE);
    alpha(.33+.67*a,()=>{
      texture(right,1352,437,355,200,.1,TEAL);
      num(second<.5?'640 × 360':'1280 × 720',1352,602,25,WHITE);
    });
    for(let k=0;k<4;k++){
      const col=colors[k],s=between(cycle,1.35+.19*k,4.25+.19*k);
      const x=mix(625,859,between(cycle,1.35,4.25))+166*(k%2)*between(cycle,.45,2.15),y=mix(246+k*125,357+(k>>1)*164,s);
      const w=mix(154,146,s),h=mix(87,144,s);
      alpha(.68,()=>{
        cable(426,400+k*21,x-w/2,y,col,k*.1,1.6);
        cable(x+w/2,y,1174,400+k*21,col,k*.1,1.6);
      });
    }
    for(let k=3;k>=0;k--){
      const col=colors[k],s=between(cycle,1.35+.19*k,4.25+.19*k);
      const x=mix(625,859,between(cycle,1.35,4.25))+166*(k%2)*between(cycle,.45,2.15),y=mix(246+k*125,357+(k>>1)*164,s);
      const w=mix(154,146,s),h=mix(87,144,s);
      c.fillStyle='#0a1b2b';c.fillRect(x-w/2,y-h/2,w,h);box(x-w/2,y-h/2,w,h,col,2.5);
      num(values[k].toFixed(2),x,y,30,col);
    }
    text(t<7.3?'第一次展开':'第二次展开',802,716,27,GOLD);
    alpha(1-between(a,0,.42),()=>text('同一格的四个通道',994,248,24,WHITE));
    alpha(between(a,.6,1),()=>text('相邻的四个位置',942,240,24,WHITE));
  });
  alpha(finish,()=>{
    const x=1322,y=439;
    texture('rgb.out.3',269,441,375,211,.08,VIO);
    text('最后 12 个通道之一',270,611,24,VIO);
    for(let i=0;i<3;i++){
      const Y=269+i*170;
      cable(460,402+i*35,633,Y,RGB[i],i*.14,2.3);
      cable(765,Y,876,Y,RGB[i],i*.14,2.3);
      cable(988,Y,x-92,y,RGB[i],i*.14,2.3);
      num(p.logits[i].toFixed(3),694,Y,31,WHITE);
      point(932,Y,49,INK);ring(932,Y,49,RGB[i],2.2);
      num(''+p.rgb[i],932,Y,32,RGB[i]);
    }
    const r=between(t,15.4,18.7)*76+6;
    c.fillStyle=rgb(p.rgb);c.fillRect(x-r,y-r,r*2,r*2);
    box(x-r,y-r,2*r,2*r,GOLD,2);
    num('('+tx+', '+ty+')',x,599,26,GOLD);
    num('RGB',931,723,22,WHITE);
  });
  caption(t<7.3?'四个通道搬到四个相邻位置。宽和高各翻一倍。':
    t<13.6?'再做一次。现在，画布上已经有 1280 × 720 个位置。':
    t<18?'把每个位置附近的特征混合，算出三个颜色分量。':
    '我们追踪的这一格，最后画成了红 92、绿 157、蓝 194。');
}
function finish(t,wipe){
  const full=between(t,1,5.6),crop=between(t,6.2,9),reveal=wipe??between(t,11,14.2);
  const zoom=2**mix(7.68,0,full);
  const w=mix(992,1024,crop),h=w*9/16;
  const x=800-w/2,y=449-h/2;
  const sw=mix(1280/zoom,496,crop),sh=sw*9/16;
  const sx=mix(tx+.5-1280/zoom*mix(.5,(tx+.5)/1280,full),733,crop),
        sy=mix(ty+.5-720/zoom*mix(.5,(ty+.5)/720,full),343,crop);
  function photo(key){
    c.save();c.imageSmoothingEnabled=sw>730;
    c.drawImage(images[key],sx,sy,sw,sh,x,y,w,h);c.restore();
  }
  if(t<19||wipe!==undefined){
    title(t<9?'退远一点，看整幅画':'蓝色还在，车轮呢？',t<9?'补训 M  ·  原始输出，未修复':'同一时刻  ·  仿真参考图只在输出后对照');
    photo('result');
    if(t<2.6){
      // A wave of neighbours fills in around the tracked output pixel.
      const cell=w/sw,offsetX=x+w*(tx+.5-sx)/sw,offsetY=y+h*(ty+.5-sy)/sh;
      c.save();c.imageSmoothingEnabled=false;c.beginPath();c.rect(x,y,w,h);c.clip();
      for(let i=-14;i<=14;i++)for(let j=-10;j<=10;j++){
        const d=Math.hypot(i,j),q=between(t,.16*d-.25,.16*d+.45);
        const xx=offsetX+(i-.5)*cell,yy=offsetY+(j-.5)*cell;
        if(q<1){
          c.fillStyle=INK;c.fillRect(xx-1,yy-1,cell+2,cell+2);
          const extent=cell*q;
          if(extent>0)c.drawImage(images.result,tx+i,ty+j,1,1,xx+(cell-extent)/2,yy+(cell-extent)/2,extent,extent);
        }
        alpha(1-between(t,1.5,2.6),()=>box(xx,yy,cell,cell,'#121d30',2.4));
      }
      c.restore();
    }
    const px=x+w*(tx+.5-sx)/sw,py=y+h*(ty+.5-sy)/sh;
    alpha(1-between(t,6,8),()=>locate(px,py,16));
    if(crop>0){
      c.save();c.beginPath();c.rect(x+w*(1-reveal),y,w*reveal,h);c.clip();photo('reference');c.restore();
      if(reveal>0&&reveal<1)path([[x+w*(1-reveal),y],[x+w*(1-reveal),y+h]],GOLD,3);
      const a=x+w*(wheel.xy[0]+.5-sx)/sw,b=y+h*(wheel.xy[1]+.5-sy)/sh;
      alpha(crop,()=>{
        locate(a,b,43);
        text('网络画面',149,413,26,AZ);
        text('仿真参考',1451,413,26,GOLD);
        num('RGB',149,469,19,DULL);num('RGB',1451,469,19,DULL);
        num(wheel.rgb.join(' '),149,510,25,WHITE);num(wheel.gt.join(' '),1451,510,25,WHITE);
      });
    }
    box(x,y,w,h,'#95c4df88',1.4);
  }else{
    title('留下来的，和丢掉的','同一开发帧的局部  ·  没有使用生成式修复');
    const items=[['result','模型输出',AZ],['reference','仿真参考',GOLD]];
    for(let j=0;j<2;j++){
      const [key,desc,col]=items[j],x=80+j*744;
      c.drawImage(images[key],788,380,422,216,x,249,696,356);
      box(x,249,696,356,col,1.7);text(desc,x+348,663,30,col);
      const a=x+(wheel.xy[0]-787.5)*696/422,b=249+(wheel.xy[1]-379.5)*356/216;
      ring(a,b,40,GOLD,2.5);
    }
    text('车漆的蓝色保住了，前轮的银色轮辋却很难辨认。',800,732,26,DULL);
  }
  caption(t<5.7?'每个位置都算出自己的颜色，拼在一起，才有了这一帧。':
    t<10.6?'画面右边的车已经是蓝色。现在盯住它的前轮。':
    t<15?'从右边拉来同一时刻的参考图，看看圈里原本有什么。':
    t<19?'参考图里的银色轮辋，在输出里只剩下一团暗色。':
    '一颗像素提供了一条线索。要画准一只轮子，还得把许多线索放对地方。');
}
const scenes=[intro,pixels,encoding,geometry,votes,memory,shuffle,finish];
function indexAt(t){return chapters.reduce((i,ch,k)=>t>=ch[0]?k:i,0)}
function draw(canvas,ims,t,option={}){
  c=canvas.getContext('2d');images=ims;time=Math.max(0,Math.min(end,t));
  c.save();c.scale(canvas.width/1600,canvas.height/900);c.lineCap='round';c.lineJoin='round';
  backdrop();
  const index=indexAt(time),elapsed=time-chapters[index][0];
  header(index);
  if(elapsed<.42&&index>0){
    const s=between(elapsed,0,.42);
    alpha(1-s,()=>scenes[index-1](time-chapters[index-1][0]));
    alpha(s,()=>scenes[index](elapsed,option.wipe));
  }else scenes[index](elapsed,option.wipe);
  c.restore();
}
root.Story={draw,chapters,end,indexAt};
})(globalThis);
