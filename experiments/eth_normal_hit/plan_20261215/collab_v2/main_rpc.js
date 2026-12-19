'use strict';
const ws = require('/usr/share/nodejs/ws');
const fs = require('node:fs');
const SID = '01a2792f-5425-7110-a1bf-7fb6386523d2';
const endpoint='/home/autodrive/.codex/app-server-control/app-server-control.sock';
const st=fs.statSync(endpoint);
if(!st.isSocket() || st.uid!==process.getuid()) throw Error('Unexpected Codex endpoint');
const client=new ws('ws+unix://'+endpoint+':/',{maxPayload:64*1024*1024,handshakeTimeout:5000,perMessageDeflate:false});
let sequence=1;
const requests=new Map();
const ready=new Promise((resolve,reject)=>{client.once('open',resolve);client.once('error',reject)});
client.on('message', data=>{
 const r=JSON.parse(data.toString());
 if (r.id!==undefined && !r.method && requests.has(r.id)){
  const [resolve,reject,t]=requests.get(r.id);
  clearTimeout(t); requests.delete(r.id);
  if(r.error)reject(Error(r.error.code+' '+String(r.error.message).slice(0,180)));
  else resolve(r.result);
 }
});
function rpc(method, params){
 return new Promise((resolve,reject)=>{
  const id=sequence++;
  requests.set(id,[resolve,reject,setTimeout(()=>reject(Error('timeout '+method)),15000)]);
  client.send(JSON.stringify({id,method,params}));
 });
}
async function init(){
 await ready;
 await rpc('initialize',{clientInfo:{name:'eth_collab_v2',title:'ETH collaboration',version:'2.0.0'},capabilities:{experimentalApi:true}});
 client.send(JSON.stringify({method:'initialized'}));
}
async function read(){
 const {thread:t}=await rpc('thread/read',{threadId:SID,includeTurns:false});
 if(t.id!==SID)throw Error('ID mismatch');
 return {id:t.id,status:t.status,cwd:t.cwd,name:t.name,ephemeral:t.ephemeral,updatedAt:t.updatedAt,source:typeof t.source==='string'?t.source:Object.keys(t.source||{}),pathPresent:Boolean(t.path)};
}
async function done(task){
 try {await init();await task()}catch(e){console.error(e.message);process.exitCode=1}
 finally{for(const v of requests.values())clearTimeout(v[2]); client.close()}
}
module.exports={SID,client,rpc,read,done};
if(require.main===module)done(async()=>console.log(JSON.stringify(await read())));
