'use strict';
const $=id=>document.getElementById(id), video=document.querySelector('video');
const title=s=>s.charAt(0).toUpperCase()+s.slice(1), pct=x=>(100*x).toFixed(1)+'%';
let config,data,stream,epoch=0,current,url,recent=[],mode='live',explanation,sortDirection=1;
function message(s=''){ $('error').hidden=!s; $('error').textContent=s }
window.onunhandledrejection=e=>message(e.reason.message);
function theme(dark){
 document.documentElement.classList.toggle('dark',dark);
 $('theme').textContent=dark?'☀':'☾';localStorage.setItem('theme',dark?'dark':'light')
}
theme(localStorage.getItem('theme')==='dark');
$('theme').onclick=()=>theme(!document.documentElement.classList.contains('dark'));
$('settings').onclick=()=>$('prefs').showModal();
async function request(route,body){
 let response;
 const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),15000);
 try{
  const options=body?{method:'POST',headers:{'X-Scanner':'local'},body}:{};
  response=await fetch('/api/'+route,{...options,signal:controller.signal,cache:'no-store'});
 }catch(e){
  throw Error('Cannot reach '+location.origin+'/api/'+route.split('?')[0]+'. Check the server window and use the URL printed there.');
 }finally{clearTimeout(timeout)}
 const json=await response.json().catch(()=>null);
 if(!response.ok||!json)throw Error(json?.error||'Local service unavailable. Check the server console.');
 return json
}
function classify(blob,model=config.selected,explain=false,target=$('target').value){
 return request('scan?'+new URLSearchParams({model,device:$('device').value,explain:+explain,target:explain?target:''}),blob)
}
function scores(root,r){
 if(!root.children.length)root.innerHTML=config.labels.map(l=>'<div class="score">'+title(l)+'<i><b></b></i><span></span></div>').join('');
 const values=r?.calibrated_probabilities||r?.raw_probabilities;
 Array.from(root.children).forEach((row,i)=>{
  const bar=row.querySelector('b');
  bar.style.width=pct(values?.[i]||0);
  bar.className=r?.class_index===i?(r.accepted===false?'low':'top'):'';
  row.querySelector('span').textContent=r?pct(values[i]):'—'
 })
}
function display(r){
 const low=r?.accepted===false;
 $('result').innerHTML=r?(low?'Uncertain':title(r.predicted_class))+'<span>'+pct(r.confidence)+'</span>':'—';
 $('result').classList.toggle('warn',low);
 $('note').classList.toggle('warn',low);
 $('note').textContent=!r?'Waiting for an image.':low?'Top guess: '+title(r.predicted_class)+'. Try another angle or check manually.':'Model confidence · Verify the material before sorting.';
 scores($('bars'),r);
 $('compareBtn').disabled=$('explain').disabled=!r;
 $('speed').textContent=r?r.timing_ms.end_to_end.toFixed(1)+' ms classification':'';
}
let retryAt=0;
function retryCamera(error){
 retryAt=performance.now()+2000;
 current=null;display(null);
 $('preview').hidden=true;
 if(smart())$('guide').hidden=$('freeze').disabled=true;
 $('local').textContent='Reconnecting';
 $('note').textContent=error.message+' Retrying in 2 seconds.';
}
function recovered(){
 if(!retryAt)return;
 retryAt=0;$('local').textContent='Local inference';
}
function release(){
 retryAt=0;

 cleanupSmart();
 epoch++;stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
 $('feed').hidden=$('controls').hidden=true;
}
function reset(next){
 release();mode=next;$('modes').hidden=next!=='live';current=null;$('sample').hidden=true;message();display(null);
 $('empty').hidden=false;$('photo').hidden=true;
 $('start').textContent=next==='live'?'Start camera':'Choose JPG or PNG';
 $('empty').querySelector('b').textContent=next==='live'?'Place one item inside the guide':'Drop a photograph here';
 $('empty').querySelector('p').textContent=next==='live'?'Use even lighting and a plain background.':'Up to 10 MiB · 12 megapixels';
 scanMode();
 for(const key of ['live','upload'])$(key).classList.toggle('activeMode',key===next)
}
function show(blob){
 current=blob;URL.revokeObjectURL(url);url=URL.createObjectURL(blob);
 $('photo').src=$('sample').src=url;$('sample').hidden=false;
 $('empty').hidden=true;$('photo').hidden=false
}
function historyList(){
 $('count').textContent='('+recent.length+')';$('history').replaceChildren();
 recent.forEach(({blob,r})=>{
  const button=document.createElement('button');button.textContent=(r.accepted?'':'Uncertain · ')+title(r.predicted_class)+' '+pct(r.confidence);
  button.onclick=()=>inspect(blob,false);$('history').append(button)
 })
}
$('clear').onclick=()=>{recent=[];historyList()};
async function inspect(blob,save=true){
 reset('upload');const id=epoch;
 $('note').textContent='Classifying…';
 const r=await classify(blob);if(id!==epoch)return;
 show(blob);display(r);
 if(save){recent.unshift({blob,r});recent.length=Math.min(6,recent.length);historyList()}
}
function selectFile(blob){
 if(!blob)return;
 if(blob.size>10485760)return message('Choose a file up to 10 MiB.');
 if(location.hash==='#compare'){release();show(blob);compare()}else inspect(blob)
}
$('file').onchange=e=>{selectFile(e.target.files[0]);e.target.value=''};
$('stage').ondragover=e=>e.preventDefault();
$('stage').ondrop=e=>{e.preventDefault();selectFile(e.dataTransfer.files[0])};
$('upload').onclick=()=>{reset('upload');$('file').click()};
$('live').onclick=()=>{if(!stream)reset('live')};
$('start').onclick=()=>mode==='live'?start():$('file').click();
$('stop').onclick=()=>reset('live');
$('cameras').onchange=()=>start($('cameras').value);
function crop(){
 const w=video.videoWidth,h=video.videoHeight;
 const scale=Math.min(video.clientWidth/w,video.clientHeight/h);
 const x=Math.floor(w*.2),y=Math.floor(h*.05),width=Math.floor(w*.8)-x,height=Math.floor(h*.95)-y;
 Object.assign($('guide').style,{left:(video.clientWidth-width*scale)/2+'px',top:(video.clientHeight-height*scale)/2+'px',width:width*scale+'px',height:height*scale+'px'});
 return {x,y,width,height}
}
function frame(){
 const {x,y,width,height}=crop(),canvas=document.createElement('canvas');
 canvas.width=width;canvas.height=height;
 canvas.getContext('2d').drawImage(video,x,y,width,height,0,0,width,height);
 return new Promise(resolve=>canvas.toBlob(resolve,'image/png'))
}
async function start(deviceId){
 reset('live');const id=epoch;
 $('note').textContent='Waiting for camera permission…';
 try{
 const source=await navigator.mediaDevices.getUserMedia({video:{deviceId:deviceId?{exact:deviceId}:undefined,width:640,height:480,frameRate:30},audio:false});
 if(id!==epoch){source.getTracks().forEach(t=>t.stop());return}
 stream=source;video.srcObject=stream;
 $('empty').hidden=true;$('feed').hidden=$('controls').hidden=false;
 await video.play();if(id!==epoch)return;
 const list=await navigator.mediaDevices.enumerateDevices().catch(()=>[]);if(id!==epoch)return;
 $('cameras').replaceChildren(...list.filter(d=>d.kind==='videoinput').map((d,i)=>new Option(d.label||'Camera '+(i+1),d.deviceId)));
 $('cameras').value=stream.getVideoTracks()[0].getSettings().deviceId;
 $('note').textContent='Preparing first prediction…';
 stream.getVideoTracks()[0].onended=()=>{if(id===epoch){reset('live');message('Camera disconnected.')}};
 if(smart()){smartLoop(id);return}
 let frames=0,n=0,last=performance.now(),rates='',busy=false,started=0;
 async function tick(){
  if(id!==epoch)return;
  video.requestVideoFrameCallback(tick);frames++;if(performance.now()<retryAt)return;
  if(busy){if(performance.now()-started>1000&&current){current=null;display(null);$('note').textContent='Waiting for a fresh frame…'}return}
  busy=true;started=performance.now();
  try{
   const sent=performance.now(),blob=await frame();if(id!==epoch)return;
   const r=await classify(blob);if(id!==epoch)return;recovered();
   const now=performance.now(),elapsed=(now-last)/1000;n++;
   if(elapsed>=1){rates='Camera '+Math.round(frames/elapsed)+' FPS · Inference '+(n/elapsed).toFixed(1)+' FPS · ';frames=n=0;last=now}
   if(now-sent>1000){display(null);$('note').textContent='Waiting for a fresh frame…';return}
   current=blob;display(r);$('speed').textContent=rates+$('speed').textContent;
  }catch(e){if(id===epoch)retryCamera(e)}finally{busy=false}
 }
 video.requestVideoFrameCallback(tick)
 }catch(e){if(id===epoch){reset('live');message('Camera unavailable. '+e.message)}}
}
$('freeze').onclick=async()=>{if(smart()){if(current)inspect(current);return}const id=epoch,blob=await frame();if(id===epoch)inspect(blob)};
window.addEventListener('pagehide',release);
document.addEventListener('visibilitychange',()=>{if(document.hidden&&stream)reset('live')});
$('view').onchange=()=>{$('map').src=$('view').value==='Original'?url:explanation[$('view').value.toLowerCase()]};
async function explain(){
 const id=++epoch;
 $('caption').textContent='Generating explanation…';$('map').hidden=true;
 const r=await classify(current,config.selected,true);if(id!==epoch)return;
 explanation=r.cam;$('map').hidden=false;$('view').onchange();
 $('caption').textContent=title(explanation.label)+' · '+explanation.status+' · Highlighted regions influence the score. They do not prove correctness.'
}
$('target').onchange=explain;
$('explain').onclick=async()=>{
 if(stream)await inspect(current);
 if(!current)return;
 $('target').value='';$('view').value='Overlay';$('cam').showModal();explain()
};
$('compareBtn').onclick=()=>{if(stream)show(current);location.hash='compare'};
$('pick').onclick=()=>$('file').click();
let comparisonInput,comparisonDevice;
const results=new Map();
function summarize(rows,labels){
 const counts=labels.map((_,i)=>rows.filter(r=>r.class_index===i).length);
 const mean=labels.map((_,i)=>rows.reduce((sum,r)=>sum+r.raw_probabilities[i],0)/rows.length);
 const leaders=values=>labels.filter((_,i)=>values[i]===Math.max(...values)).map(title);
 return {counts,mean,winners:leaders(counts),soft:leaders(mean)}
}
function renderVotes(){
 const rows=[...results.values()],total=rows.length;
 const {counts,mean,winners,soft}=summarize(rows,config.labels);
 const high=Math.max(...counts);
 $('consensus').hidden=false;
 $('agreement').textContent=winners.join(' / ')+' · '+high+' of '+total+' ('+pct(high/total)+')';
 $('votes').replaceChildren(...counts.map((count,i)=>{
  const chip=document.createElement('span');
  chip.textContent=title(config.labels[i])+' '+count;
  if(count===high)chip.className='leading';
  return chip
 }));
 $('disagreement').textContent=high===total?'':winners.length>1?'Tied vote. Inspect the individual predictions.':
  high<=total/2?'No majority. Try another angle.':'Models disagree. Check the material manually.';
 $('soft').textContent=soft.join(' / ')+' · '+pct(Math.max(...mean))+' mean score'
}
function policy(r){
 return r.accepted===null?'Uncalibrated':r.accepted?'Calibrated':'Uncertain'
}
function cards(){return Array.from(document.querySelectorAll('.pair article'))}
function renderRows(){
 $('runs').replaceChildren();
 for(const [key,r] of results){
  const row=$('runs').insertRow();
  for(const value of [config.models[key],title(r.predicted_class),pct(r.confidence),policy(r),r.timing_ms.inference.toFixed(1)+' ms']){
   row.insertCell().textContent=value
  }
  const actions=row.insertCell();
  cards().forEach((card,i)=>{
   const btn=document.createElement('button');btn.textContent=i?'Right':'Left';
   btn.onclick=()=>{card.querySelector('select').value=key;compare();$('pairHead').scrollIntoView()};
   actions.append(btn)
  })
 }
}
async function compare(all=false){
 const id=++epoch,blob=current;
 message();
 if(blob!==comparisonInput||comparisonDevice!==$('device').value){
  comparisonInput=blob;comparisonDevice=$('device').value;results.clear();
 }
 const keys=Object.keys(config.models);
 const pair=cards().map(card=>card.querySelector('select').value);
 $('allModels').disabled=!blob||all;
 $('explainPair').disabled=true;
 $('progress').textContent='';
 $('matrix').hidden=$('consensus').hidden=true;
 for(const card of cards()){
  card.querySelector('div').replaceChildren();
  card.querySelector('figure').replaceChildren();
  card.querySelector('h2').textContent=blob?'Classifying...':'Choose a photo';
  card.querySelector('p').textContent=''
 }
 if(!blob)return;
 try{
  for(const key of new Set(all?[...pair,...keys]:pair)){
   if(!results.has(key)){
    if(all)$('progress').textContent=results.size+' / '+keys.length+' · '+config.models[key];
    const result=await classify(blob,key);
    if(id!==epoch)return;
    results.set(key,result)
   }
   if(all){$('matrix').hidden=false;renderRows()}
  }
  cards().forEach((card,i)=>{
   const r=results.get(pair[i]);
   card.querySelector('h2').textContent=title(r.predicted_class)+' · '+pct(r.confidence);
   scores(card.querySelector('div'),r);
   card.querySelector('p').textContent=policy(r)+' · '+r.timing_ms.inference.toFixed(1)+' ms inference'+(r.explainable?'':' · Grad-CAM unavailable')
  });
  $('explainPair').disabled=!pair.some(k=>results.get(k).explainable);
  if(results.size===keys.length){
   $('matrix').hidden=false;renderRows();renderVotes();
   $('progress').textContent=keys.length+' configurations complete'
  }
 }catch(e){
  if(id===epoch){message(e.message);$('progress').textContent='Incomplete. Retry to resume.'}
 }finally{if(id===epoch)$('allModels').disabled=false}
}
async function explainPair(){
 const id=++epoch,blob=current,target=$('pairTarget').value;
 $('explainPair').disabled=true;
 for(const card of cards())card.querySelector('figure').replaceChildren();
 try{
  for(const card of cards()){
   const key=card.querySelector('select').value,figure=card.querySelector('figure');
   if(!results.get(key)?.explainable){figure.textContent='Grad-CAM supports WasteCNN and MobileNetV3-Large.';continue}
   figure.textContent='Generating Grad-CAM...';
   const {cam}=await classify(blob,key,true,target);
   if(id!==epoch)return;
   if(cam.status!=='ok'){figure.textContent='Heatmap unavailable: '+cam.status;continue}
   const img=new Image();img.alt='Grad-CAM for '+cam.label;img.src=cam.overlay;
   const caption=document.createElement('figcaption');
   caption.textContent='Grad-CAM · '+title(cam.label)+' · Highlights contributing regions only.';
   figure.replaceChildren(img,caption)
  }
 }catch(e){if(id===epoch)message(e.message)}
 finally{if(id===epoch)$('explainPair').disabled=false}
}
const tables={original:'Original architectures',adaptation:'Domain adaptation',benchmark:'Latency and storage',calibration:'Calibration',public:'Independent public test',personal:'Personal test',distribution:'Material counts',splits:'Dataset splits',preprocessing:'Preprocessing',loss:'Training loss'};
function report(column){
 const key=$('table').value,rows=data.tables[key],root=$('report');
 root.replaceChildren();
 if(!rows){root.textContent='Evaluation pending.';return}
 const label=document.createElement('p');
 label.textContent=['public','personal'].includes(key)?'Independent test · three-seed means':'Development results · validation and benchmarks';
 root.append(label);
 const wrap=document.createElement('div'),table=document.createElement('table'),head=table.insertRow();
 wrap.className='scroll';wrap.append(table);root.append(wrap);
 const columns=Object.keys(rows[0]);
 for(const k of columns){const th=document.createElement('th');th.textContent=k+' ↕';th.onclick=()=>{sortDirection*=-1;report(k)};head.append(th)}
 const filtered=rows.filter(row=>Object.values(row).join(' ').toLowerCase().includes($('search').value.toLowerCase()));
 if(column)filtered.sort((a,b)=>sortDirection*String(a[column]).localeCompare(String(b[column]),undefined,{numeric:true}));
 for(const row of filtered){
  const tr=table.insertRow();
  for(const k of columns){const v=row[k];tr.insertCell().textContent=typeof v==='number'&&!Number.isInteger(v)?v.toFixed(4):v}
 }
 for(const plot of ({adaptation:['efficiency'],benchmark:['frontier'],calibration:['reliability','coverage'],public:['public'],personal:['personal']}[key]||[])){
  const img=new Image();img.src='/api/'+plot;img.alt=plot;root.append(img)
 }
}
function route(){
 const key=['home','compare','experiments','about'].includes(location.hash.slice(1))?location.hash.slice(1):'scan';
 if(key!=='compare'){comparisonInput=null;results.clear()}
 if(key!=='scan'){if(stream&&current)show(current);release()}
 document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==key);
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+key));
 message();
 if(key==='compare')compare();
 if(key==='scan'){if(current&&!stream)inspect(current,false);else if(!stream)reset(mode)}
 if(key==='experiments'&&data)report();
}
async function init(){
 config=await request('config');$('local').textContent='Local inference';
 $('materials').textContent=config.labels.map(title).join('　 /　 ');
 $('target').add(new Option('Predicted class',''));
 config.labels.forEach((l,i)=>$('target').add(new Option(title(l),i)));
 config.devices.forEach(d=>$('device').add(new Option(d==='cpu'?'CPU':'CUDA',d)));
 function model(){ $('model').textContent=config.models[config.selected]+' · '+$('device').selectedOptions[0].text }
 model();$('device').onchange=()=>{model();if(stream)start();else route()};
 for(const key of [config.selected,Object.keys(config.models).find(k=>k.includes('waste_cnn'))]){
  const card=document.createElement('article');card.innerHTML='<select aria-label="Comparison model"></select><h2></h2><div></div><p></p><figure></figure>';
  const select=card.firstChild;
  for(const [k,v] of Object.entries(config.models))select.add(new Option(v,k));
  select.value=key||Object.keys(config.models)[0];select.onchange=()=>compare();document.querySelector('.pair').append(card)
 }
 $('allModels').onclick=()=>compare(true);
 $('explainPair').onclick=explainPair;
 config.labels.forEach((label,i)=>$('pairTarget').add(new Option(title(label),i)));
 $('pairTarget').onchange=()=>compare();
 window.onhashchange=route;route();$('start').disabled=false;
 data=await request('reports');
 $('policy').textContent='Temperature '+data.temperature.toFixed(5)+' · Threshold '+pct(data.threshold)+' · Unknown validation rejection '+pct(data.rejection);
 for(const [k,v] of Object.entries(tables))$('table').add(new Option(v,k));
 $('table').onchange=()=>{$('search').value='';report()};$('search').oninput=()=>report();report()
}

function smart(){return $('strategy').value==='smart'}
let cleanupSmart=()=>{};
function scanMode(){
 $('calibrate').hidden=$('hint').hidden=!smart();
 $('feed').lastElementChild.textContent=smart()?'Foreground crop':'Fixed guide';
 $('guide').classList.toggle('tracked',smart());
 $('guide').hidden=smart();
 $('freeze').disabled=smart();
 if(mode==='live')$('empty').querySelector('b').textContent=smart()?'Clear the view before calibration':'Place one item inside the guide'
}
$('strategy').onchange=()=>{if(stream)start($('cameras').value);else reset('live')};
function canvasOf(width,height){
 const c=document.createElement('canvas');c.width=width;c.height=height;return c
}
function encode(c,type='image/png'){
 return new Promise(resolve=>c.toBlob(resolve,type,.93))
}
function smartLoop(id){
 const w=video.videoWidth,h=video.videoHeight,small=Math.round(320*h/w);
 const full=canvasOf(w,h),pair=canvasOf(320,small*2),ctx=pair.getContext('2d');
 let revision=0,calibration=0,ready=false,busy=false,previous,average,lastScore=0;
 let rates='',frames=0,scans=0,last=performance.now(),lastFrame=last;
 function clearResult(text){
  previous=average=current=null;
  $('guide').hidden=$('preview').hidden=$('freeze').disabled=true;
  
  display(null);$('speed').textContent=rates;$('note').textContent=text
 }
 function calibrate(){
  revision++;ready=false;calibration=performance.now()+2000;
  clearResult('Keep still with empty hands for two seconds.');
  $('calibrate').disabled=true
 }
 $('calibrate').disabled=false;$('calibrate').onclick=calibrate;
 clearResult('Sit normally with empty hands, then click Calibrate background.');
 const timer=setInterval(()=>{
  const now=performance.now();
  if(current&&now-lastScore>500)clearResult('Waiting for a fresh prediction.');
  if(now-lastFrame>1500){$('speed').textContent='Camera paused';$('calibrate').disabled=false}
 },150);
 cleanupSmart=()=>{clearInterval(timer);$('calibrate').disabled=true;$('calibrate').onclick=null;
  $('preview').hidden=true;$('input').width=1;cleanupSmart=()=>{}};
 async function tick(){
  if(id!==epoch)return;
  video.requestVideoFrameCallback(tick);
  const now=performance.now();lastFrame=now;frames++;
  if(now-last>=1000){
   const dt=(now-last)/1000;
   $('speed').textContent=rates='Camera '+Math.round(frames/dt)+' FPS · Inference '+(scans/dt).toFixed(1)+' FPS';
   frames=scans=0;last=now
  }
  if(!ready){
   if(!calibration)return;
   if(now<calibration){$('note').textContent='Clear the scene · '+Math.ceil((calibration-now)/1000)+' s';return}
   ctx.drawImage(video,0,0,320,small);ready=true;calibration=0;$('calibrate').disabled=false
  }
  if(busy||now<retryAt)return;
  busy=true;
  const version=revision,valid=()=>id===epoch&&version===revision;
  try{
   full.getContext('2d').drawImage(video,0,0);
   ctx.drawImage(full,0,small,320,small);
   const proposal=await request('locate',await encode(pair,'image/jpeg'));
   if(!valid())return;
   if(!proposal.box){recovered();clearResult(proposal.status);return}
   const box=proposal.box;
   if(!previous||box.some((v,i)=>Math.abs(v-previous[i])>.13)){
    clearResult('Hold the item steady.');previous=box;return
   }
   previous=box;
   const [x,y,right,bottom]=box.map((v,i)=>Math.round(v*(i%2?h:w)));
   const cut=canvasOf(right-x,bottom-y);
   cut.getContext('2d').drawImage(full,-x,-y);
   const blob=await encode(cut);
   if(!valid())return;
   const raw=await classify(blob);
   if(!valid())return;
   recovered();scans++;
   const end=performance.now();
   if(end-now>500){clearResult('Waiting for a fresh prediction.');return}
   const scale=Math.min(video.clientWidth/w,video.clientHeight/h);
   Object.assign($('guide').style,{left:((video.clientWidth-w*scale)/2+x*scale)+'px',
    top:((video.clientHeight-h*scale)/2+y*scale)+'px',width:cut.width*scale+'px',height:cut.height*scale+'px'});
   const preview=$('input');preview.width=cut.width;preview.height=cut.height;
   preview.getContext('2d').drawImage(cut,0,0);
   $('guide').hidden=$('preview').hidden=$('freeze').disabled=false;
   const alpha=1-Math.exp(-(end-lastScore)/160);
   average=raw.calibrated_probabilities.map((p,i)=>average?average[i]+alpha*(p-average[i]):p);
   const best=average.indexOf(Math.max(...average));
   current=blob;lastScore=end;
   // Never promote a rejected frame or display a previous label as the current prediction.
   const stable=best===raw.class_index;
   display({...raw,calibrated_probabilities:average,class_index:best,predicted_class:config.labels[best],
    confidence:average[best],accepted:stable&&raw.accepted&&average[best]>=config.threshold});
   $('note').textContent=(stable?'Smoothed scores':'Changing view')+' · Current frame: '+title(raw.predicted_class)+' '+pct(raw.confidence)+(raw.accepted?' · Verify manually.':' · Uncertain.');
   $('speed').textContent=rates+' | '+Math.round(end-now)+' ms total';
  }catch(e){if(valid()){clearResult('');retryCamera(e)}}finally{busy=false}
 }
 video.requestVideoFrameCallback(tick)
}

async function boot(){
 $('start').disabled=true;
 try{await init()}
 catch(error){
  message(error.message);
  if(!config){$('local').textContent='Server offline';setTimeout(boot,3000)}
 }
}
boot();
