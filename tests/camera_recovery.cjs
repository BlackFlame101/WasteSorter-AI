const vm=require('node:vm'),assert=require('node:assert/strict'),fs=require('node:fs');
const code=fs.readFileSync("app/web/studio.js","utf8").replace(/boot\(\);\s*$/,'');
async function test(mode){
 let tick,now=100,stopped=false,requests=0;
 const el=()=>({classList:{toggle(){}},style:{},children:[],querySelector:()=>({}),lastElementChild:{},replaceChildren(){},getContext:()=>({drawImage(){}}),toBlob:f=>f(new Blob(['test']))});
 const video={...el(),videoWidth:640,videoHeight:480,play:async()=>{},requestVideoFrameCallback:f=>tick=f};
 const nodes={strategy:{value:mode}};
 const track={stop(){stopped=true},getSettings:()=>({})};
 const ctx=vm.createContext({window:{addEventListener(){}},localStorage:{getItem(){},setItem(){}},document:{documentElement:el(),querySelector:()=>video,createElement:el,addEventListener(){},getElementById:k=>nodes[k]??=el()},navigator:{mediaDevices:{enumerateDevices:async()=>[],getUserMedia:async()=>({getTracks:()=>[track],getVideoTracks:()=>[track]})}},performance:{now:()=>now},setInterval:()=>1,clearInterval(){},setTimeout,clearTimeout,URLSearchParams,AbortController,location:{origin:'http://localhost'},fetch:async()=>{if(++requests===1)throw Error('Failed to fetch');return {ok:true,json:async()=>({status:'Waiting',predicted_class:'metal',confidence:.9,timing_ms:{end_to_end:12}})}}});
 await vm.runInContext(code+";config={labels:[],selected:'a'};start()",ctx);
 if(mode==='smart'){nodes.calibrate.onclick();now+=2100}
 await tick();assert.equal(stopped,false);assert.equal(nodes.local.textContent,'Reconnecting');
 now+=100;await tick();assert.equal(requests,1);
 now+=2100;await tick();assert.equal(requests,2);assert.equal(nodes.local.textContent,'Local inference');
 assert.equal(stopped,false);nodes.stop.onclick();assert.equal(stopped,true);
 console.log(mode,'recovery passed')
}
test('smart').then(()=>test('standard'))
