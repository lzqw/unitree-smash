'use strict';
// Require actual child records from the managed app-server, never a model's self-report.
const UUID=/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
const plain=new Set(['agentMessage','userMessage','reasoning','plan','contextCompaction']);
function check(v,m){if(!v)throw Error(m)}
class ProofError extends Error {
  constructor(code,message,extra={}) { super(message); this.code=code; Object.assign(this,extra); }
}
function allowed(item, sid, deep){
  if(plain.has(item.type))return true;
  if(!deep)return false;
  if(item.type==='subAgentActivity')return UUID.test(item.agentThreadId);
  return item.type==='collabAgentToolCall' && item.senderThreadId===sid &&
    ['spawnAgent','wait','listAgents','closeAgent'].includes(item.tool);
}
// A child may emit framework-only collaboration bookkeeping while returning its
// text.  These events do not grant tools or access.  The old check required
// every child item to be plain text and therefore rejected completed reviews
// containing the legitimate `wait` and parent-interaction records.
function childAllowed(item, childSid, parentSid){
  if(plain.has(item.type))return true;
  if(item.type==='subAgentActivity')
    return item.kind==='interacted' && item.agentThreadId===parentSid;
  return item.type==='collabAgentToolCall' && item.tool==='wait' &&
    item.senderThreadId===childSid && item.status==='completed' &&
    Array.isArray(item.receiverThreadIds) && item.receiverThreadIds.length===0;
}
function childIds(turn,sid){
  const ids=new Set();
  for(const i of turn.items||[]){
    if(i.type==='collabAgentToolCall'&&i.tool==='spawnAgent'&&i.status==='completed'&&Array.isArray(i.receiverThreadIds))
      for(const id of i.receiverThreadIds)ids.add(id);
    if(i.type==='subAgentActivity'&&i.kind==='started'&&UUID.test(i.agentThreadId))ids.add(i.agentThreadId);
  }
  check(ids.size<=2,'more than two reviewers');
  for(const id of ids)check(UUID.test(id)&&id!==sid,'invalid child');
  return [...ids];
}
function validateChildItems(items,childSid,parentSid){
  for(const item of items||[]){
    if(!childAllowed(item,childSid,parentSid))
      throw new ProofError('SECURITY_REJECTED','child event has invalid lineage or tool',
        {child:childSid,itemType:item.type,kind:item.kind||null,agentThreadId:item.agentThreadId||null});
  }
}
function validateParentItems(items,sid,ids){
  const set=new Set(ids);
  for(const item of items||[]){
    if(plain.has(item.type))continue;
    if(item.type==='subAgentActivity'){
      if(!set.has(item.agentThreadId) || !['started','completed','interacted'].includes(item.kind))
        throw new ProofError('SECURITY_REJECTED','parent references unknown child',{agentThreadId:item.agentThreadId||null});
      continue;
    }
    if(item.type==='collabAgentToolCall' && allowed(item,sid,true))continue;
    throw new ProofError('SECURITY_REJECTED','parent contains unapproved event',{itemType:item.type});
  }
}
async function proof(sid,turn,rpc,options={}) {
  const ids=childIds(turn,sid);
  validateParentItems(turn.items,sid,ids);
  const graceMs=Number.isFinite(options.graceMs)?Math.max(0,options.graceMs):60000;
  const pollMs=Number.isFinite(options.pollMs)?Math.max(100,options.pollMs):2000;
  const children=[];
  for(const id of ids){
    const started=Date.now();
    let t,last,link;
    while(true){
      const meta=await rpc('thread/read',{threadId:id,includeTurns:false});
      t=meta.thread;
      link=t.source?.subAgent?.thread_spawn;
      if(!(t.id===id&&(t.parentThreadId===sid||link?.parent_thread_id===sid)))
        throw new ProofError('SECURITY_REJECTED','wrong child parent',{child:id});
      const turns=(await rpc('thread/turns/list',{threadId:id,limit:3,sortDirection:'desc',itemsView:'full'})).data;
      last=turns[0];
      validateChildItems(last?.items,id,sid);
      if(last?.status==='completed')break;
      if(Date.now()-started>=graceMs)
        throw new ProofError('PARTIAL','child did not reach a verified terminal state',
          {child:id,observed:last?.status||'missing'});
      await new Promise(resolve=>setTimeout(resolve,pollMs));
    }
    const msg=last.items.filter(i=>i.type==='agentMessage').at(-1)?.text?.trim();
    if(!msg)throw new ProofError('SECURITY_REJECTED','no child answer',{child:id});
    children.push({thread:id,parent:sid,turn:last.id,status:last.status,tools:0,
      role:t.agentRole||link?.agent_role||null,model:t.model,effort:t.reasoningEffort,
      answer_sha256:require('node:crypto').createHash('sha256').update(msg).digest('hex')});
  }
  return children;
}
module.exports={proof,allowed,childAllowed,ProofError};
