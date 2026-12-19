'use strict';
const {SID,done,rpc,read,client}=require('./main_rpc');
const fs=require('node:fs'),crypto=require('node:crypto'),path=require('node:path');
const V=__dirname,dir=path.join(V,'cycle/state'),key=process.argv[2];
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const policy='860743f2a5ab6356a205bad06881b1dfd5dfd6ae2b635e02481d4e069fc66734';
function check(b,m){if(!b)throw Error(m)}
function get(n){return JSON.parse(fs.readFileSync(path.join(dir,n+'.json')))}
function put(n,v,replace=false){
 const dest=path.join(dir,n+'.json'),tmp=dest+'.'+process.pid+'.tmp';
 const fd=fs.openSync(tmp,'wx',0o600);
 try{fs.writeFileSync(fd,JSON.stringify(v)+'\n');fs.fsyncSync(fd)}finally{fs.closeSync(fd)}
 if(replace)fs.renameSync(tmp,dest);else{fs.linkSync(tmp,dest);fs.unlinkSync(tmp)}
 const d=fs.openSync(dir,'r');fs.fsyncSync(d);fs.closeSync(d);
}
function safe(){
 for(const p of ['control/STOP','cycle/control/STOP','cycle/state/HALTED'])check(!fs.existsSync(path.join(V,p)),'stop');
 check(sha(fs.readFileSync(path.join(V,'POLICY_B2.md')))===policy,'policy');
}
async function latest(view='notLoaded'){
 const t=(await rpc('thread/turns/list',{threadId:SID,limit:1,sortDirection:'desc',itemsView:view})).data[0];
 check(t,'empty thread');return t;
}
async function run(){
 safe();
 check(/^(boot|[a-z]+-[0-9]{1,2}-[0-9]{1,3})$/.test(key),'turn key');
 const first=key==='boot',research=key.startsWith('answer-'),readonly=research||key.startsWith('notice-')||key.startsWith('triage-')||key.startsWith('review-');
 const prompt=first?fs.readFileSync(path.join(V,'cycle/repair.txt'),'utf8'):fs.readFileSync(0,'utf8');
 if(first){
  check(sha(prompt)==='a2207f8c37c821723e58537d3b799d53cf1394cd6c210b17184bd4641f904cf2','boot digest');
  check(sha(fs.readFileSync(path.join(V,'../done/ETH-20261215-T02-v1.done.json')))==='556a19b9c630ecd1f4456726d6f64fc8b44e893d3684e22e502d60992de4e7a4','receipt');
 }else{
  const s=get('status');
  check(s.mode==='ACTIVE'&&s.policy===policy&&s.request===key&&s.request_sha===sha(prompt),'unbound request');
 }
 const night=fs.readFileSync(path.join(V,'NIGHT_20261215.md'),'utf8');
 check(sha(night)==='d8c18e324c8e532b005ef09185b6387842fa7026c68edfc3ad6158504d8b535c','night policy');
 const notice='[COLLAB_V2 NIGHT] 本次正式用户授权，优先于旧版额度与夜间调度。\n'+night+'\n';
 const delivered=notice+prompt;
 const previous=first?'01a279d0-6a4c-7051-af50-732fd146420a':get('head').turn;
 const st=await read(),last=await latest();
 check(['idle','notLoaded'].includes(st.status.type)&&!st.ephemeral&&st.cwd==='/home/autodrive'&&st.source==='exec','not idle owner');
 check(last.status==='completed'&&last.id===previous,'stale head');
 check(!fs.existsSync(path.join(dir,key+'-intent.json')),'already reserved');
 const resumed=await rpc('thread/resume',{threadId:SID,excludeTurns:true});
 check(resumed.thread.id===SID&&resumed.thread.status.type==='idle'&&(await latest()).id===previous,'conflict');
 const override=readonly?{approvalPolicy:'never',sandboxPolicy:{type:'readOnly',networkAccess:false}}:{};
 // A read-only review may narrow the session. Restore at most the original B2 ceiling.
 if(first)put('ceiling',{policy:resumed.sandbox&&resumed.sandbox.type,approval:resumed.approvalPolicy});
 else if(!readonly&&get('ceiling').policy==='dangerFullAccess'&&resumed.sandbox?.type==='readOnly'
         &&/^(answer|notice|triage|review)-/.test(get('head').key)&&resumed.approvalPolicy===get('ceiling').approval){
  check(get('ceiling').approval==='never','permission mismatch');
  override.sandboxPolicy={type:'dangerFullAccess'};
 }
 safe();
 const info={key,thread:SID,previous,policy,prompt_sha:sha(prompt),delivered_sha:sha(delivered),night:sha(night)};
 put(key+'-intent',{...info,when:Date.now()});
 const queued=[];let hook=null;
 client.on('message',buf=>{
  const x=JSON.parse(buf.toString());
  if(x.method==='turn/completed'&&x.params.threadId===SID){if(hook)hook(x.params.turn);else queued.push(x.params.turn)}
 });
 const a=await rpc('turn/start',{threadId:SID,input:[{type:'text',text:delivered}],...override});
 const id=a.turn.id;
 check(id&&a.turn.status==='inProgress','not accepted');
 info.turn=id;put(key+'-started',{...info,when:Date.now()});console.log('TURN_STARTED',key,SID,id);
 await new Promise((ok,bad)=>{
  const timer=setTimeout(()=>bad(Error('timeout')),readonly?480000:10800000);
  hook=t=>{if(t.id===id){clearTimeout(timer);if(t.status==='completed')ok();else bad(Error('turn failed'))}};
  queued.forEach(hook);
 });
 const t=await latest('full');
 check(t.id===id&&t.status==='completed','turn drift');
 const u=t.items.find(i=>i.type==='userMessage');
 check(u?.content.some(c=>c.type==='text'&&c.text===delivered),'prompt mismatch');
 const tools=t.items.filter(i=>!['userMessage','agentMessage','reasoning','plan'].includes(i.type));
 if(readonly&&!research)check(tools.length===0,'unexpected tool');
 if(research)check(tools.every(i=>['webSearch','commandExecution','contextCompaction'].includes(i.type)),'unexpected research action');
 const text=t.items.filter(i=>i.type==='agentMessage').at(-1)?.text?.trim();
 check(text&&Buffer.byteLength(text)<100000,'invalid reply');
 const out={...info,when:Date.now(),actions:tools.length,text};
 put(key+'-completed',out);put('head',info,true);
 console.log('TURN_COMPLETED',key,id);
}
done(async()=>{try{await run()}catch(e){
 if(/^(boot|[a-z]+-[0-9]{1,2}-[0-9]{1,3})$/.test(key)&&!fs.existsSync(path.join(dir,key+'-completed.json'))){
  try{put(key+'-error',{when:Date.now(),error:e.message.slice(0,160)})}catch{}
 }
 throw e;
}});
