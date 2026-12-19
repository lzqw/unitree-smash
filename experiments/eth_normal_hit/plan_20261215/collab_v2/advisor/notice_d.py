"""Observe only the single, already delivered BD2 handover. No send operation."""
import sys,os,hashlib,time,json
from pathlib import Path
V=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(V))
import bridge,probe
A=V/'advisor'
KEY='bd2-handover-20261216'
NOTICE=('[BD2_NOTICE_1216] D（ETH）你好，C 按用户授权同步新版协作共识。这是后台说明，不是任务。'
        '请保持当前仿真、训练和所有后台进程原样继续，不停机、不重跑、不切换计划。'
        '你主导训练并独占 GPU，自主排障和决策，不等批准。A 负责转述，C 负责运维。'
        'B（01a2792f）已确认只按需提供深度方案、依据、独立验漏和最小实验建议。'
        f'可随时在终端使用 B={V}/ask_b ，然后 "$B" submit --rev 版本 "问题和证据" 后台咨询。'
        '重大架构变化、指标矛盾或昂贵实验可用 "$B" submit --pair --rev 版本 "问题和证据" 同时请 B 结合历史出方案和独立临时只读会话找反例，'
        '用 "$B" get 编号 --rev 版本 取答。由你验证和取舍，冻结区及安全质量约束不变。'
        f'速查卡 {V}/ASK_B.md ，续接时请保留入口。'
        '无需为此运行命令或暂停工作。请在接下来的自然回复或进度消息中简短写 D_ACK_BD2 并说明已知 submit、--pair、get，随后照原节奏继续。')
SHA=hashlib.sha256(NOTICE.encode()).hexdigest()


def require(ok,why):
    if not ok:raise RuntimeError(why)


def observe():
    start=json.loads((A/'notice-intent.json').read_bytes())
    require(start['eth']==bridge.ETH and start['sha']==SHA,'wrong target')
    path=probe.TRANSCRIPT
    require(path.resolve()==path and path.lstat().st_uid==os.getuid() and path.lstat().st_nlink==1,'invalid log')
    record=A/'notice-receipt.json'
    result=json.loads(record.read_bytes()) if record.is_file() else {}
    with path.open('rb') as f:
        pos=max(0,path.stat().st_size-16*1024*1024)
        f.seek(pos)
        if pos:f.readline()
        for line in f:
            if b'BD2_NOTICE_1216' not in line and b'D_ACK_BD2' not in line:continue
            try:r=json.loads(line)
            except ValueError:continue
            n=r.get('step_index',-1)
            if n<=start['baseline']:continue
            text=r.get('content','')
            if r.get('source')!='MODEL' and '[BD2_NOTICE_1216]' in text and str(V/'ask_b') in text:
                result['delivered']=dict(index=n,at=r['created_at'],type=r['type'])
            if (r.get('source')=='MODEL' and r.get('type')=='PLANNER_RESPONSE' and
                    r.get('status')=='DONE' and n>result.get('delivered',{}).get('index',10**12)):
                messages=[text]+[json.dumps(c.get('args'),ensure_ascii=False) for c in r.get('tool_calls',[])
                                  if c.get('name') in ('notify_user','update_focus','send_message_to_user')]
                for msg in messages:
                    if 'D_ACK_BD2' in msg:
                        pos=msg.index('D_ACK_BD2')
                        result.setdefault('ack',dict(index=n,at=r['created_at'],text=msg[max(0,pos-12):pos+210]))
    if result and (not record.exists() or result!=json.loads(record.read_bytes())):
        bridge.private_record(record,result)
    return result


def wait_ack(seconds):
    from events import Watch,MODIFY
    path=probe.TRANSCRIPT
    stop=time.monotonic()+seconds
    with Watch([path.parent],MODIFY) as watch:
        st=path.lstat()
        result=observe()
        while 'ack' not in result and time.monotonic()<stop:
            events=watch.read(max(0,stop-time.monotonic()))
            if not any(filename==path.name for _,filename,*_ in events):continue
            old=st
            st=path.lstat()
            require(path.resolve()==path and st.st_uid==os.getuid() and st.st_nlink==1,'invalid log')
            if os.path.samestat(old,st) and st.st_size>=old.st_size:
                with path.open('rb') as stream:
                    stream.seek(max(0,old.st_size-4096))
                    if b'D_ACK_BD2' not in stream.read():continue
            result=observe()
    return result


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['--wait']:
        result=wait_ack(12*3600)
        print('BD2 receipt', 'acknowledged' if 'ack' in result else 'window expired')
    elif sys.argv[1:]==['--observe']:
        print(json.dumps(observe(),ensure_ascii=False))
    else:raise SystemExit(64)
