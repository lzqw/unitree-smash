# T00 · 28 次模拟到底向前看了几拍

派单号 `ETH-20261215-T00-v1`　｜　目标窗口 `ETH / 3beec21c-c111-4b32-842b-ae1ae22316a5`　｜　待执行。只运行本页一次，结果直接回复当前 ETH 对话。相同派单号已有结果则复述该结果，不重跑。

**权限边界**　只读下面列出的 ETH 包和指定的高层模型，只用一条 CPU 计算线程。禁止训练、GPU、Isaac、网络、改文件、装包、Git 操作、写日志、变更进程、派生任务或自动继续。禁止查看、遍历或经链接访问 `/home/autodrive/LZQW/` 下的 `EXP.1/`、`EXP2/`、`EXP-paper/EXP.1/`、`EXP-paper/EXP.2/`、`unitree_smash/configs/shuttle_physics_v2.json`、`experiments/eth_normal_hit/runs/champion_physx_v2/` 及其他归档。保护现有质量、USD、权重和报告。若命令或权限不符，只报阻塞点，别改环境或尝试其他模型。

**要回答的问题**　对同一批 32 个宏状态，以固定权重、相同 28 次模拟做 D1 和 D2 配对。测纯搜索耗时、真正展开第二次我方决策的根数、最终选择有第二层证据的根数与改判数。此小样本只用于决定先改展开分配还是先改内核，不能证明胜率、物理闭环或实时达标。

## 唯一执行块

在本机 Bash 原样运行。已隔离可见 GPU、Python 字节码、外层线程和用户 Python 搜索路径。只调用指定加载函数，不调用验证脚本的 `main`、占位跳扣或正式评测入口。预计几十秒内结束，若超过 90 秒只让本命令超时退出。

```bash
cd /home/autodrive/LZQW/experiments/eth_normal_hit || exit 1
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    timeout 90s /home/autodrive/Isaac/env_isaaclab/bin/python -IB - <<'PY'
from pathlib import Path
import hashlib, json, sys, time
E = Path("/home/autodrive/LZQW/experiments/eth_normal_hit")
assert Path.cwd() == E and E.resolve() == E
az = E / "embodied_alphazero"
bundle = E / "runs/champion_physx_real_L41/embodied_alphazero/embodied_alphazero_champion.pt"
hashes = {
    bundle: "6bc1cc291ab9ff7591643f3a9da5361d5dfce8da4767e255ea7e0c5a0621049f",
    az / "models_and_mcts.py": "180636e8f79687af27568926d2e616e3d6d866a40989e469910c5a594168bc69",
    az / "esmsg.py": "895386d6fb828199a4b944c9804980ed2e8c298af50ac31af4c37ee7448a8629",
    az / "training_and_eval.py": "d0d66aa4ec86ab19e12435073b41704991d4d4d64b3561c2b89d372d00bbbdfc",
    az / "verify_closed_loop_executor.py": "8a54f5ed4b2bf395907a5cd463dadf43cf7d513a105259c5537893e119fd2054",
    E / "shuttle_perception.py": "36cfa344d12a66de7cd9fc061c9b942f99df36b8cfa96ae8b3ce518abe5f22ba",
}
for f in list(hashes) + [E / s for s in ("__init__.py","config.py","deployment_adapter.py","models.py")] + [az / "__init__.py",az / "executor_bridge.py"]:
    p = E
    for part in f.relative_to(E).parts:
        p = p / part
        assert not p.is_symlink(), str(p)
    assert f.is_file() and f.resolve() == f, str(f)
    if f in hashes:
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[f], str(f)
sys.path.insert(0, str(E.parent))
import numpy as np
import torch
from eth_normal_hit.embodied_alphazero import OpponentLeague
from eth_normal_hit.embodied_alphazero.verify_closed_loop_executor import load_embodied_alphazero_router
torch.set_num_interop_threads(1)
torch.manual_seed(20261215)
rng = np.random.default_rng(20261215)
m = load_embodied_alphazero_router(bundle, n_sims=28).mcts
assert m.cfg.shuttle_physics_mode == "eth_real" and abs(m.cfg.drag_k - 1/4.1) < 1e-7
league = OpponentLeague(m.cfg)
states = [league.sample_initial_rally_state(rng, force_profile_idx=i % 4)[0] for i in range(32)]
for s in states:
    s.allow_defer = False
def search(s, d):
    return m.search(s, n_sims=28, temperature=0.0, max_depth=d)
def count_child_visits(edge):
    children = edge.opp_children or []
    return sum(e.visits for c in children if c is not None for e in c.edges.values())
times, chosen = {1:[],2:[]}, {1:[],2:[]}
any_child, selected_child, visits, mismatch = [], [], [], []
with torch.inference_mode():
    for s in states[:4]:
        for d in (1,2):
            search(s,d)
    for i,s in enumerate(states):
        for d in ((1,2) if i % 2 == 0 else (2,1)):
            t0 = time.perf_counter_ns()
            result = search(s,d)
            times[d].append((time.perf_counter_ns() - t0) / 1e6)
            chosen[d].append(int(result["action_id"]))
            assert int(np.sum(result["visit_counts"])) == 28
    # Replay outside the timing loop. Capture only the in-memory root.
    expand = m._expand_node
    root = []
    def traced(*args, **kwargs):
        node = expand(*args, **kwargs)
        if not root:
            root.append(node)
        return node
    m._expand_node = traced
    try:
        for i,s in enumerate(states):
            root.clear()
            out = search(s,2)
            a = int(out["action_id"])
            if chosen[2][i] != a:
                mismatch.append(i)
            by_action = {int(k):count_child_visits(e) for k,e in root[0].edges.items()}
            visits.append(sum(by_action.values()))
            if visits[-1] > 0:
                any_child.append(i)
            if by_action[a] > 0:
                selected_child.append(i)
            assert 0 <= by_action[a] <= visits[-1] <= 28
    finally:
        del m._expand_node
def stats(d):
    a = np.asarray(times[d])
    return dict(p50_ms=round(float(np.median(a)),3), p95_ms=round(float(np.percentile(a,95)),3),
                max_ms=round(float(a.max()),3), over_8ms=int((a > 8).sum()), over_10ms=int((a > 10).sum()))
print(json.dumps(dict(task="ETH-20261215-T00-v1", seed=20261215, states=32, sims=28,
    torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
    d1=stats(1), d2=stats(2), d2_any_roots=len(any_child), d2_selected_roots=len(selected_child),
    d2_child_visits=sum(visits), d2_visit_denominator=32*28,
    changed_ids=[i for i in range(32) if chosen[1][i]!=chosen[2][i]],
    zero_depth2_ids=[i for i,n in enumerate(visits) if n==0], replay_mismatch_ids=mismatch)))
PY
```

## 回执与止步

只发末行 JSON、退出码和一句判断。若失败只发派单号、退出码、首个异常及位置。不要保存原始轨迹或回传权重。`replay_mismatch_ids` 非空先查确定性。`d2_selected_roots < 32` 时报告缺乏二层证据的比例。若 D2 超过 8 ms，报告频次。两者可同时发生。32 个状态的 P95 仅作排障，正式 P99 另测。没有改判也不能判定搜索无用。本单到此结束。
