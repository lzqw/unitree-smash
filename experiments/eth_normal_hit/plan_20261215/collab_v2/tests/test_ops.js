'use strict';
const {start,idle,OID}=require('../ops/wake');
const assert=require('node:assert/strict');
const life=()=>({terminal:true,id:'previous'});
const calls=[];
const rpc=async(method,p)=>{
 assert.equal(p.threadId,'01a279a8-d22f-7993-9af9-89be8b4bd53b');
 calls.push(method);
 const thread={id:OID,cwd:'/home/autodrive',status:{type:'idle'},source:'exec',ephemeral:false,
  path:'/home/autodrive/.codex/sessions/2026/12/15/rollout-2026-12-15T20-23-58-'+OID+'.jsonl'};
 if(method==='thread/read'||method==='thread/resume')return {thread};
 if(method==='thread/turns/list')return {data:[{status:'completed',id:'previous'}]};
 assert.equal(method,'turn/start');
 return {turn:{id:'new',status:'inProgress'}};
};
(async()=>{
 assert.equal(await idle(rpc,()=>({terminal:false,id:'previous'})),null);
 assert.equal(await idle(rpc,()=>({terminal:true,id:'different'})),null);
 await assert.rejects(start(rpc,life,'previous',()=>{throw Error('recovered')},()=>{}));
 assert(!calls.includes('turn/start'));
 let reserved=0;
 assert.equal(await start(rpc,life,'previous',()=>{},()=>reserved++),'new');
 assert.equal(reserved,1);assert.equal(calls.filter(c=>c==='turn/start').length,1);
 console.log('offline RPC checks passed: target, busy, stale, recovered, single dispatch');
})().catch(e=>{console.error(e);process.exitCode=1});
