'use strict';
const assert=require('node:assert/strict');
const {proof,allowed}=require('../advisor/deep');
const sid='01a2792f-5425-7110-a1bf-7fb6386523d2';
const children=['00000000-0000-0000-0000-000000000001','00000000-0000-0000-0000-000000000002'];
const start=id=>({type:'subAgentActivity',kind:'started',agentThreadId:id});
const interact=parent=>({type:'subAgentActivity',kind:'interacted',agentThreadId:parent});
const wait=child=>({type:'collabAgentToolCall',tool:'wait',status:'completed',senderThreadId:child,receiverThreadIds:[]});
const task={items:children.map(start)};
function fake(parent=sid,action='agentMessage',status='completed',extra=[]){
  return async (method,p)=>{
    if(method==='thread/read')return {thread:{id:p.threadId,parentThreadId:parent,reasoningEffort:'ultra'}};
    assert.equal(method,'thread/turns/list');
    const e=typeof extra==='function'?extra(p.threadId):extra;
    return {data:[{id:p.threadId,status,items:[...e,{type:action,text:'critical review'}]}]};
  };
}
(async()=>{
  assert.equal((await proof(sid,task,fake())).length,2);
  const framework={items:[start(children[0]),start(children[1])]};
  assert.equal((await proof(sid,framework,fake(sid,'agentMessage','completed',id=>[interact(sid),wait(id)]))).length,2);
  assert.equal((await proof(sid,{items:[{type:'agentMessage',text:'I spawned two reviewers'}]},fake())).length,0);
  assert.equal((await proof(sid,{items:[start(children[0]),start(children[0])]},fake())).length,1);
  assert.equal(allowed(task.items[0],sid,false),false);
  await assert.rejects(proof(sid,task,fake('wrong')));
  await assert.rejects(proof(sid,task,fake(sid,'commandExecution')));
  await assert.rejects(proof(sid,task,fake(sid,'agentMessage','inProgress',[]),{graceMs:0}),/terminal state/);
  await assert.rejects(proof(sid,{items:[...task.items,{type:'fileChange'}]},fake()));
  await assert.rejects(proof(sid,{items:[start(children[0]),start(children[1]),{type:'subAgentActivity',kind:'interacted',agentThreadId:'00000000-0000-0000-0000-000000000099'}]},fake()),/unknown child/);
  await assert.rejects(proof(sid,{items:[start(children[0]),start(children[1]),{type:'collabAgentToolCall',tool:'wait',status:'completed',senderThreadId:children[0],receiverThreadIds:[children[1]]}]},fake()));
  console.log('BD3 native reviewer identity, completion, isolation and tool checks passed');
})().catch(e=>{console.error(e);process.exitCode=1});
