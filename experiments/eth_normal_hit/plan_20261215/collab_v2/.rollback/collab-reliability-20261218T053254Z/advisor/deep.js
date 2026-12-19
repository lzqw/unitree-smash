'use strict';
// Require actual child records from the managed app-server, never a model's self-report.
const UUID=/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/;
const plain=new Set(['agentMessage','userMessage','reasoning','plan','contextCompaction']);
function check(v,m){if(!v)throw Error(m)}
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
async function proof(sid,turn,rpc) {
  check(turn.items.every(i=>allowed(i,sid,true)),'unexpected non-review tool');
  const ids=new Set();
  for(const i of turn.items){
    if(i.type==='collabAgentToolCall'&&i.tool==='spawnAgent'&&i.status==='completed')
      for(const id of i.receiverThreadIds)ids.add(id);
    if(i.type==='subAgentActivity'&&i.kind==='started')ids.add(i.agentThreadId);
  }
  check(ids.size<=2,'more than two reviewers');
  const children=[];
  for(const id of ids){
    check(UUID.test(id)&&id!==sid,'invalid child');
    const {thread:t}=await rpc('thread/read',{threadId:id,includeTurns:false});
    const link=t.source?.subAgent?.thread_spawn;
    check(t.id===id&&(t.parentThreadId===sid||link?.parent_thread_id===sid),'wrong parent');
    const turns=(await rpc('thread/turns/list',{threadId:id,limit:3,sortDirection:'desc',itemsView:'full'})).data;
    const last=turns[0];
    check(last?.status==='completed' &&
      last.items.every(i=>childAllowed(i,id,sid)),'child not completed or used tools');
    const msg=last.items.filter(i=>i.type==='agentMessage').at(-1)?.text?.trim();
    check(msg,'no child answer');
    children.push({thread:id,parent:sid,turn:last.id,status:last.status,tools:0,
      role:t.agentRole||link?.agent_role||null,model:t.model,effort:t.reasoningEffort,
      answer_sha256:require('node:crypto').createHash('sha256').update(msg).digest('hex')});
  }
  return children;
}
module.exports={proof,allowed};
