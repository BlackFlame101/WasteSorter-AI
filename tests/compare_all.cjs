const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync('app/web/studio.js','utf8');
const logic=source.slice(source.indexOf('let comparisonInput'),source.indexOf('const tables='));
function element(){
 const nodes={};
 return {children:[],querySelector:key=>nodes[key]??=element(),replaceChildren(...children){this.children=children},
 insertRow:element,insertCell:element,append(){}}
}
const pair=[element(),element()],nodes={},$=key=>nodes[key]??=element();
pair.forEach((card,i)=>card.querySelector('select').value='m'+i);
const config={labels:['glass','metal'],models:Object.fromEntries(Array.from({length:13},(_,i)=>['m'+i,'Model '+i]))};
let calls=0;
const ctx=vm.createContext({$,config,current:{},epoch:0,document:{querySelectorAll:()=>pair,createElement:element},
 message(e){if(e)throw Error(e)},scores(){},pct:x=>x,title:x=>x,Image:class{},
 async classify(blob,key,explain){
  calls++;
  if(explain)return {cam:{label:'glass',overlay:'test',status:'ok'}};
  const i=Number(key.slice(1))%2;
  return {class_index:i,raw_probabilities:i?[.1,.9]:[.6,.4],timing_ms:{inference:12},explainable:true}
 }});
vm.runInContext(logic,ctx);
(async()=>{
 await ctx.compare();await ctx.compare(true);
 assert.equal(calls,13);
 assert.match($('agreement').textContent,/glass.*7 of 13/);
 assert.match($('soft').textContent,/metal/);
 assert.equal($('votes').children.length,2);
 await ctx.explainPair();
 assert.equal(calls,15);
 for(const card of pair)assert.equal(card.querySelector('figure').children.length,2);
 ctx.current={};await ctx.compare();
 assert.equal(calls,17);assert.equal($('consensus').hidden,true);
 const row={class_index:0,raw_probabilities:[1,0]};
 assert.equal(ctx.summarize([row,{class_index:1,raw_probabilities:[0,1]}],config.labels).winners.length,2);
 console.log('Comparison tests passed')
})()
