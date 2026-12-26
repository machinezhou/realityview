// Usage from the project root: NODE_PATH=... node white/diagnostics/export_story.cjs runs/<fresh-directory>
// Requires @napi-rs/canvas 0.1.80, Noto CJK fonts and FFmpeg (libx264).
const {createCanvas,loadImage}=require('@napi-rs/canvas');
const {spawn}=require('node:child_process');
const {once}=require('node:events');
const {mkdirSync,writeFileSync}=require('node:fs');
const {resolve,join}=require('node:path');
const source=resolve('docs/design/architecture');
for(const s of ['tensors/sample.js','optics.js','story.js'])require(join(source,s));
async function render(out){
  if(!/^runs\/[a-zA-Z0-9_-]+$/.test(out))throw Error('Choose a new runs/ directory');
  mkdirSync(out);
  const images={};
  for(const file of Object.keys(RV_SAMPLE.files))images[file.split('.')[0]]=await loadImage(join(source,'tensors',file));
  const canvas=createCanvas(1920,1080),fps=24;
  const meta=join(out,'chapters.txt');
  writeFileSync(meta,';FFMETADATA1\ntitle=一滴蓝，去了哪里？ · RealityView\n'+Story.chapters.map(([start,title],i)=>{
    const end=Story.chapters[i+1]?.[0]??Story.end;
    return '[CHAPTER]\nTIMEBASE=1/1000\nSTART='+start*1000+'\nEND='+end*1000+'\ntitle='+title+'\n';
  }).join(''));
  const proc=spawn('ffmpeg',['-nostdin','-v','error','-n','-f','rawvideo','-pixel_format','rgba',
    '-video_size','1920x1080','-framerate',String(fps),'-i','-','-f','ffmetadata','-i',meta,
    '-map_metadata','1','-map_chapters','1','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p',
    '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','7',
    '-crf','16','-preset','fast','-movflags','+faststart',join(out,'RealityView.mp4')],{stdio:['pipe','inherit','inherit']});
  const done=once(proc,'close');
  try{
    for(let i=0;i<Story.end*fps;i++){
      Story.draw(canvas,images,i/fps);
      if(i===0)writeFileSync(join(out,'cover.png'),canvas.toBuffer('image/png'));
      // Retain a frame until the pipe has finished consuming its underlying pixels.
      if(!proc.stdin.write(canvas.data()))await once(proc.stdin,'drain');
    }
  }finally{proc.stdin.end()}
  if((await done)[0]!==0)throw Error('FFmpeg failed');
}
render(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1});
