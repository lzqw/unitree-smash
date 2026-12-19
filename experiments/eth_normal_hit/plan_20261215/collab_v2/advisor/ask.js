'use strict';
// The managed app-server owns B. This client starts one authorized turn and
// reconciles that same turn. It never retries turn/start.
const fs=require('node:fs'), net=require('node:net'), crypto=require('node:crypto');
const question=fs.readFileSync(0,'utf8').trim();
if(!question || question.includes('\0') || Buffer.byteLength(question)>65536){
  console.error('请提供 1 至 65536 字节的非空问题。'); process.exit(64);
}
const {SID,read,done,rpc,client}=require('../main_rpc');
const {proof,allowed,ProofError}=require('./deep');
const {MODEL,build,buildLegacy}=require('./prompt');
const deep=process.env.ETH_B_ASYNC==='1'&&process.env.ETH_B_DEEP==='1';
const effort=deep?'ultra':'max', serviceTier='fast';
const ref=process.env.ETH_B_ASYNC==='1'?process.env.ETH_B_REF:'';
const text=(process.env.ETH_B_LEGACY==='1'?buildLegacy:build)(question,ref,process.env.ETH_B_REV||'',deep);
const requestSha=crypto.createHash('sha256').update(text).digest('hex');
function check(ok,msg){if(!ok)throw Error(msg)}
async function latest(view='notLoaded'){
  return (await rpc('thread/turns/list',{threadId:SID,limit:1,sortDirection:'desc',itemsView:view})).data[0];
}
async function listTurn(id){
  const xs=(await rpc('thread/turns/list',{threadId:SID,limit:100,sortDirection:'desc',itemsView:'full'})).data;
  return xs.find(x=>x.id===id);
}
function proxy(){return new Promise((ok,fail)=>{const s=net.connect(7897,'127.0.0.1');
  s.setTimeout(3000,()=>s.destroy(Error('proxy timeout')));s.once('error',fail);s.once('connect',()=>{s.destroy();ok()});});}
async function waitForTurn(id,softMs=900000){
  let eventDone=false,closed=false;
  const onMessage=raw=>{try{const x=JSON.parse(raw.toString());
    if(x.method==='turn/completed'&&x.params?.threadId===SID&&
       (x.params.turnId===id||x.params.turn?.id===id))eventDone=true;
  }catch{}};
  client.on('message',onMessage);client.once('close',()=>{closed=true});
  const until=Date.now()+softMs;
  while(Date.now()<until){
    if(eventDone)return 'EVENT';
    try{const t=await listTurn(id);if(t?.status==='completed')return 'COMPLETED';
      if(['failed','interrupted'].includes(t?.status))return t.status.toUpperCase();
    }catch{if(closed)return 'DISCONNECTED';}
    await new Promise(r=>setTimeout(r,2000));
  }
  return 'TIMEOUT_RUNNING';
}
function jsonResult(o){
  if(o.answer&&!o.answer_sha256)o.answer_sha256=crypto.createHash('sha256').update(o.answer).digest('hex');
  if(process.env.ETH_B_ASYNC==='1')console.log(JSON.stringify(o)); else if(o.answer)console.log(o.answer);
}
async function finishTurn(id,waitState){
  if(waitState==='TIMEOUT_RUNNING'||waitState==='DISCONNECTED'){
    jsonResult({verdict:'UNKNOWN',reason_code:waitState,turn:id,request_sha256:requestSha});return;
  }
  const turn=await listTurn(id);
  check(turn?.status==='completed','原回合未完成或无法核验');
  check(turn.items.some(i=>i.type==='userMessage'&&i.content.some(c=>c.type==='text'&&c.text===text)),
    '原回合请求摘要不匹配');
  check(turn.items.every(i=>allowed(i,SID,deep)),'检测到主回合非评审操作');
  let children=[];
  if(deep){
    try{children=await proof(SID,turn,rpc,{graceMs:60000,pollMs:2000});}
    catch(e){
      const verdict=e instanceof ProofError?e.code:'UNKNOWN';
      const answer=turn.items.filter(i=>i.type==='agentMessage').at(-1)?.text?.trim();
      jsonResult({verdict,reason_code:e.code||'PROOF_FAILED',turn:id,children_audit:e.children||[],
        answer,answer_unverified:Boolean(answer)});return;
    }
    console.error('B_CHILDREN',JSON.stringify(children));
  }
  const answer=turn.items.filter(i=>i.type==='agentMessage').at(-1)?.text?.trim();
  check(answer,'缺少专家答复');
  if(process.env.ETH_B_ASYNC==='1')console.error('B_VERIFIED',id);
  jsonResult({verdict:'PASS',reason_code:'COMPLETED_VERIFIED',turn:id,request_sha256:requestSha,
    children_audit:children,execution_tools:0,answer});
}
done(async()=>{
  await proxy();
  const t=await read(),prev=await latest();
  if(process.env.ETH_B_RECONCILE==='1'){
    const turnId=process.env.ETH_B_TURN;
    check(/^[0-9a-f-]{36}$/.test(turnId||''),'对账回合号无效');
    const observed=await listTurn(turnId);
    if(!observed || observed.status!=='completed'){
      jsonResult({verdict:'UNKNOWN',reason_code:'RECONCILE_PENDING',turn:turnId,request_sha256:requestSha});
      return;
    }
    await finishTurn(turnId,'COMPLETED');
    return;
  }
  check(t.source==='exec'&&t.cwd==='/home/autodrive'&&!t.ephemeral&&
    ['idle','notLoaded'].includes(t.status.type)&&prev?.status==='completed','专家忙或上轮未正常结束，本次未提交');
  const m=(await rpc('model/list',{limit:100})).data.find(x=>x.model===MODEL);
  check(m?.supportedReasoningEfforts.some(x=>x.reasoningEffort===effort)&&m.additionalSpeedTiers.includes(serviceTier),
    '指定模型、推理强度或加速档不可用');
  const r=await rpc('thread/resume',{threadId:SID,excludeTurns:true,model:MODEL,serviceTier,
    approvalPolicy:'never',sandbox:'read-only',config:{features:{ultrafast_mode:true,fast_mode:true,
      shell_tool:false,unified_exec:false,apps:false,hooks:false,plugins:false,multi_agent:deep,multi_agent_v2:deep,
      browser_use:false,computer_use:false,image_generation:false,memories:false},agents:{max_depth:1,max_threads:3},
      web_search:'disabled',model_reasoning_effort:effort}});
  check(r.thread.id===SID&&r.thread.status.type==='idle'&&(await latest()).id===prev.id&&
    (await read()).status.type==='idle','专家状态变化，本次未提交');
  if(process.env.ETH_B_ASYNC==='1')console.error('B_INTENT',prev.id);
  const a=await rpc('turn/start',{threadId:SID,input:[{type:'text',text}],model:MODEL,effort,environments:[],
    serviceTier,approvalPolicy:'never',sandboxPolicy:{type:'readOnly',networkAccess:false}});
  const id=a.turn.id;check(id&&a.turn.status==='inProgress','turn not accepted');
  console.error('已提交',SID,id,MODEL,effort,serviceTier);
  await finishTurn(id,await waitForTurn(id));
}).catch(e=>{jsonResult({verdict:'FAILED',reason_code:e.code||'CLIENT_ERROR',error:String(e.message||e)});process.exitCode=1});
