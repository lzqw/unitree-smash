"""T20: CPU-only paired search profile. No control loop, simulator or actuator I/O."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import time
import uuid
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
import torch

E = Path("/home/autodrive/LZQW/experiments/eth_normal_hit")
P = E / "plan_20261215"
AZ = E / "embodied_alphazero"
N_STATES, N_SIMS, SEED = 128, 28, 20261220
BASE = E / "runs/next_l41"
RECEIPTS = (
    "60c15ba61b2c29cd3b16f64008258ae44dd6646bdd1e1b5e6bf56eeae0df27f7",
    "1f715e706a17216a6b1d9ff3b6be90994a31b337aad05faac0f54bb7d47f6491",
)
SOURCES = {
    "next_l41/contract.py": "f90b47debc96edce590895415e670859dedb65c93adb9eb97595f248a8fb66fa",
    "shuttle_perception.py": "36cfa344d12a66de7cd9fc061c9b942f99df36b8cfa96ae8b3ce518abe5f22ba",
    "embodied_alphazero/models_and_mcts.py": "180636e8f79687af27568926d2e616e3d6d866a40989e469910c5a594168bc69",
    "embodied_alphazero/esmsg.py": "895386d6fb828199a4b944c9804980ed2e8c298af50ac31af4c37ee7448a8629",
    "embodied_alphazero/verify_closed_loop_executor.py": "8a54f5ed4b2bf395907a5cd463dadf43cf7d513a105259c5537893e119fd2054",
    "embodied_alphazero/training_and_eval.py": "d0d66aa4ec86ab19e12435073b41704991d4d4d64b3561c2b89d372d00bbbdfc",
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_path(p):
    p.relative_to(E)
    for d in (*reversed(p.parents), p):
        require(not d.is_symlink(), f"symlink: {d}")


def checked(p, sha=None):
    check_path(p)
    st = p.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, f"not a private regular file: {p}")
    data = p.read_bytes()
    if sha:
        require(hashlib.sha256(data).hexdigest() == sha, f"digest mismatch: {p}")
    return data


def preflight():
    extra = ("__init__.py", "config.py", "deployment_adapter.py", "models.py",
             "embodied_alphazero/__init__.py", "embodied_alphazero/executor_bridge.py")
    fingerprints = {}
    for name in (*SOURCES, *extra, "next_l41/profile_control.py", "tests/next_l41/test_profile_control.py"):
        fingerprints[name] = hashlib.sha256(checked(E/name, SOURCES.get(name))).hexdigest()
    for idx, digest in enumerate(RECEIPTS):
        job = f"ETH-20261215-T0{idx}-v1"
        r = json.loads(checked(P/"done"/(job + ".done.json"), digest))
        require(r["job_id"] == job and r["status"] == "DONE" and r["exit_code"] == 0, job)
    metrics = r["metrics"]
    require(metrics["parity_passed"] and metrics["rejection_tests_all_passed"], "T01 precondition")
    manifest = json.loads(checked(BASE/"T01"/job/"manifest.json", metrics["manifest_file_sha256"]))
    expected = manifest.pop("manifest_sha256")
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    require(expected == metrics["manifest_sha256"] == hashlib.sha256(raw).hexdigest(), "T01 manifest")
    return {"source_sha256": fingerprints, "receipt_sha256": RECEIPTS,
            "contract_sha256": expected, "manifest_file_sha256": metrics["manifest_file_sha256"],
            "known_router_mismatch": metrics["key_diffs"]["router_vs_solver_vs_r7_speed_mps"]}


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    require(a.size > 0 and np.isfinite(a).all(), "empty or non-finite measurements")
    return {"n": int(a.size), "mean": float(a.mean()), "p50": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


class Meter:
    """Exclusive spans. Child time is charged once, even across recursive calls."""
    def __init__(self, clock=time.perf_counter_ns):
        self.clock = clock
        self.stack = []
        self.ns = Counter()
        self.calls = Counter()
        self.root = None

    def wrap(self, label, fn):
        def measured(*args, **kwargs):
            self.stack.append([label, 0])
            start = self.clock()
            try:
                val = fn(*args, **kwargs)
                if label == "expand" and self.root is None:
                    self.root = val
                return val
            finally:
                duration = self.clock() - start
                _, children = self.stack.pop()
                self.ns[label] += duration - children
                self.calls[label] += 1
                if self.stack:
                    self.stack[-1][1] += duration
        return measured

    def install(self, stack, m, mod, es):
        # The imported RK4 aliases have different consumers. Wrap both, once.
        for obj, method, label in (
            (m, "_expand_node", "expand"),
            (m.ood_barrier, "compute_action_legality_and_geometry", "geometry"),
            (mod, "solve_ballistic_return_command", "normal_solve"),
            (m.t_opp, "batch_generate_leaf_summaries", "opponent_batch"),
            (m.t_opp, "generate_opponent_responses", "opponent_scalar"),
            (mod, "_rk4_step_np", "rk4_shoot_and_batch"),
            (es, "_rk4_step_np", "rk4_scalar_trajectory"),
            (m.net, "forward", "network_policy_value"),
            (m.net, "predict_values_only", "network_leaf_value"),
            (m.m_phys.net, "forward", "network_chance"),
            (m.p_nat.net, "forward", "network_prior"),
            (m.m_phys, "predict_batch", "chance_pre_post"),
            (m, "_simulate", "selection_backup"),
        ):
            stack.enter_context(patch.object(obj, method, self.wrap(label, getattr(obj, method))))

    def finish(self, total_ns):
        require(not self.stack, "unclosed span")
        spent = sum(self.ns.values())
        self.ns["dispatch_other"] = total_ns - spent
        require(min(self.ns.values()) >= 0, "overlapping timers")
        groups = Counter()
        for name, value in self.ns.items():
            if name.startswith("rk4_"):
                group = "opponent_rk4"
            elif name.startswith("network_"):
                group = "networks"
            elif name in ("expand", "selection_backup", "dispatch_other"):
                group = "tree_and_dispatch"
            elif name.startswith("opponent_"):
                group = "opponent_non_rk4"
            else:
                group = name
            groups[group] += value
        return {key: value / 1e6 for key, value in groups.items()}


def depth_evidence(root, selected):
    visits = {}
    for aid, edge in root.edges.items():
        visits[aid] = [sum(e.visits for e in child.edges.values()) if child else 0
                       for child in edge.opp_children or []]
    count = sum(sum(x) for x in visits.values())
    require(0 <= count <= N_SIMS, "invalid D2 visits")
    return {"any": count > 0, "child_visits": count,
            "selected": sum(visits[selected]) > 0,
            "selected_both": len(visits[selected]) == 2 and min(visits[selected]) > 0,
            "selected_visits": visits[selected], "deep_edges": sum(sum(x) > 0 for x in visits.values()),
            "root_actions": len(root.edges), "selected_root_visits": root.edges[selected].visits}


def run_paired(m, states, mod, es):
    def search(s, d):
        return m.search(s, n_sims=N_SIMS, temperature=0.0, max_depth=d)

    # Warm-up reuses in-panel states. Only unmodified, uninstrumented calls enter latency.
    for i in range(4):
        for d in (1, 2):
            search(states[i], d)
    rows = []
    for i, s in enumerate(states):
        row = {"index": i, "profile": i % 4}
        for d in ((1, 2) if i % 2 == 0 else (2, 1)):
            start = time.perf_counter_ns()
            out = search(s, d)
            ms = (time.perf_counter_ns() - start) / 1e6
            require(int(out["visit_counts"].sum()) == N_SIMS, "unexpected simulation count")
            require(np.isfinite(out["q_values"]).all(), "non-finite Q")
            row[f"d{d}"] = {"ms": ms, "action": int(out["action_id"]),
                              "counts": out["visit_counts"].tolist(), "q": out["q_values"].tolist()}
        rows.append(row)
    # Paired diagnostic replay only. No timing hook is present in the first pass.
    example = None
    for i, (s, row) in enumerate(zip(states, rows)):
        for d in ((2, 1) if i % 2 == 0 else (1, 2)):
            meter = Meter()
            item = row[f"d{d}"]
            with ExitStack() as stack:
                meter.install(stack, m, mod, es)
                start = time.perf_counter_ns()
                out = search(s, d)
                duration = time.perf_counter_ns() - start
            item["groups_ms"] = meter.finish(duration)
            item["detail_ms"] = {k: v / 1e6 for k, v in meter.ns.items()}
            item["calls"] = dict(meter.calls)
            item["instrumented_ms"] = duration / 1e6
            item["matched"] = (item["action"] == out["action_id"] and item["counts"] == out["visit_counts"].tolist()
                               and item["q"] == out["q_values"].tolist())
            root = meter.root
            item["evidence"] = depth_evidence(root, item["action"])
            if d == 2 and example is None and item["evidence"]["root_actions"] >= 12:
                example = (i, s, root)
    return rows, example


def summary(items):
    raw = [x["ms"] for x in items]
    instr = [x["instrumented_ms"] for x in items]
    def agg(field):
        keys = sorted({k for x in items for k in x[field]})
        return {k: stats([x[field].get(k, 0.0) for x in items]) for k in keys}
    groups = agg("groups_ms")
    top = sorted(groups, key=lambda k: -groups[k]["mean"])[:3]
    return {"wall_ms": stats(raw), "over_8_ms": sum(t > 8 for t in raw), "over_10_ms": sum(t > 10 for t in raw),
            "instrumented_wall_ms": stats(instr),
            "instrumented_delta_ms": stats(np.subtract(instr, raw)),
            "replay_mismatch_ids": [i for i, x in enumerate(items) if not x["matched"]],
            "groups_ms": groups, "exclusive_ms": agg("detail_ms"), "calls_per_root": agg("calls"),
            "top3_by_mean_exclusive_ms": [[k, groups[k]["mean"]] for k in top],
            "evidence": {k: sum(x["evidence"][k] for x in items) for k in
                         ("any", "selected", "selected_both", "child_visits")},
            "root_legal_count_histogram": dict(Counter(x["evidence"]["root_actions"] for x in items)),
            "selected_action_histogram": dict(Counter(x["action"] for x in items))}


def response_probes(m, mod, example):
    """No extra search. Audit a real root and hold all but the recovery y fixed."""
    if example is None:
        return {"status": "BLOCKED", "reason": "no root with all twelve ground alternatives"}
    i, st, root = example
    ids = [a for a in root.edges if m.catalog[a].skill_id == 1 and m.catalog[a].zone_id == 1]
    ids.sort(key=lambda a: m.catalog[a].recovery_id)
    require([m.catalog[a].recovery_id for a in ids] == [0, 1, 2], "expected center/left/right")
    cps = [root.edges[a].chance_pred for a in ids]
    pressure, opp, tr = m.t_opp.batch_generate_leaf_summaries(st, cps)
    # The production cache uses the first (k,z) continuation for all three recovery choices.
    def leaf(j, source):
        k = m.catalog[ids[j]].skill_id
        onehot = np.eye(3, dtype=np.float32)[k]
        x = np.stack([np.concatenate([cps[j].s_next_self, opp[source, b], st.theta_opp,
                                      onehot, tr[source, b]]) for b in range(2)]).astype(np.float32)
        v = m.net.predict_values_only(torch.from_numpy(x)).numpy()
        return float(np.dot([float(pressure[source]), 1.0 - float(pressure[source])], v))

    rows = []
    for j, a in enumerate(ids):
        cached = float(root.edges[a].leaf_neg_v_opp)
        direct = leaf(j, j)
        rows.append({"action": a, "ready_xy": m.catalog[a].ready_xy_m,
                     "next_xy": cps[j].s_next_self[:2].tolist(), "cached_v": cached,
                     "per_action_v": direct, "cached_minus_direct": cached - direct,
                     "first_key_reconstruction_error": abs(leaf(j, 0) - cached)})
    controlled = []
    for y in (0.58, -0.58):
        next_self = cps[0].s_next_self.copy()
        next_self[1] = y
        controlled.append(replace(cps[0], s_next_self=next_self))
    probs, opponents, batch = m.t_opp.batch_generate_leaf_summaries(st, controlled)
    comparisons = []
    for j, cp in enumerate(controlled):
        pairs = m.t_opp.generate_opponent_responses(st, cp, rng=None)
        single = m.t_opp.batch_generate_leaf_summaries(st, [cp])
        for b, (prob, child) in enumerate(pairs):
            scalar = mod.encode_macro_state_vector(child)[40:]
            diff = np.abs(scalar - batch[j, b])
            comparisons.append({
                "recovery_y": float(cp.s_next_self[1]), "branch": ("lift", "attack")[b],
                "prob_abs": abs(float(prob) - float(probs[j] if not b else 1 - probs[j])),
                "opp_abs_max": float(np.max(np.abs(child.s_opp - opponents[j, b]))),
                "pos_abs_max_m": float(diff[[0, 1, 2, 6, 7, 8, 12, 13, 14]].max()),
                "vel_abs_max_mps": float(diff[[3, 4, 5, 9, 10, 11]].max()),
                "midtime_abs_s": float(diff[15]), "cov_abs": float(diff[16]),
                "same_kernel_batch_vs_single_max": float(np.max(np.abs(single[2][0, b] - batch[j, b]))),
                "scalar_attack_or_lift_mid_y_m": float(scalar[7]),
                "batch_attack_or_lift_mid_y_m": float(batch[j, b, 7])})
    return {"status": "OBSERVED", "panel_index": i, "cache_key": [1, 1], "root_cache": rows,
            "controlled_only_next_y_changes": comparisons,
            "wrong_reuse_attack_mid_y_error_m": abs(float(batch[0, 1, 7] - batch[1, 1, 7])),
            "control_lift_mid_y_error_m": abs(float(batch[0, 0, 7] - batch[1, 0, 7])),
            "interpretation": "Native scalar and batched sampling grids and shooting iterations differ. "
                              "Cross-path deltas measure summary discrepancy, not integrated ground truth."}


def invalid_probe(m, state):
    # Independent necessary condition. No DEFER. Even stationary, both skills violate net clearance.
    st = replace(state, s_self=state.s_self.copy(), allow_defer=False)
    st.s_self[0] = 1.49
    st.s_self[3] = 0.
    margins = {sk.name: float(sk.x_safe_net_m - st.s_self[0] - sk.dx_drift_m)
               for sk in m.catalog.skills.values()}
    require(all(v < 0 for v in margins.values()), "counterexample does not invalidate every skill")
    mask, _, _ = m.ood_barrier.compute_action_legality_and_geometry(st, m.catalog, m.cfg)
    allowed = np.flatnonzero(mask > .5).tolist()
    return {"x_m": float(st.s_self[0]), "vx_mps": 0, "defer": False, "net_margin_m": margins,
            "independent_valid_ids": [], "returned_ids": allowed, "unsafe_reopen": bool(allowed),
            "sent_to_controller": False}


def main():
    meta = preflight()
    sys.path.insert(0, str(E.parent))
    from eth_normal_hit.next_l41 import contract
    from eth_normal_hit.embodied_alphazero import OpponentLeague, esmsg, models_and_mcts as mod
    from eth_normal_hit.embodied_alphazero.verify_closed_loop_executor import load_embodied_alphazero_router

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "thread budget")
    az_path, sha = contract.resolve_t01_input_paths(E)["az_bundle"]
    contract.verify_safe_regular_file(az_path, allowed_root=E, expected_sha256=sha)
    meta["az_sha256"] = sha
    m = load_embodied_alphazero_router(az_path, n_sims=N_SIMS).mcts
    require(m.device.type == "cpu" and m.cfg.shuttle_physics_mode == "eth_real"
            and abs(m.cfg.drag_k - 1/4.1) < 1e-7, "unsafe device or mode")
    league = OpponentLeague(m.cfg)
    states = [league.sample_initial_rally_state(rng, force_profile_idx=i % 4)[0] for i in range(N_STATES)]
    for st in states:
        st.allow_defer = False
    def state_hash():
        h = hashlib.sha256()
        for st in states:
            for array in (mod.encode_macro_state_vector(st), st.traj_ball.positions_m,
                          st.traj_ball.velocities_mps, st.traj_ball.times_s, st.traj_ball.cov_pos_m2):
                h.update(array.tobytes())
        return h.hexdigest()
    inputs = state_hash()
    with torch.inference_mode():
        rows, example = run_paired(m, states, mod, esmsg)
        require(inputs == state_hash(), "panel mutated")
        checks = {}
        for name, fn, args in (("recovery_and_scalar", response_probes, (m, mod, example)),
                               ("all_invalid", invalid_probe, (m, states[0]))):
            try:
                checks[name] = fn(*args)
            except Exception as exc:
                checks[name] = {"status": "BLOCKED", "reason": repr(exc)}
    d1, d2 = [summary([row[key] for row in rows]) for key in ("d1", "d2")]
    diffs = [r["index"] for r in rows if r["d1"]["action"] != r["d2"]["action"]]
    groups = set(d1["groups_ms"]) | set(d2["groups_ms"])
    inc = {name: d2["groups_ms"].get(name, {"mean": 0})["mean"]
           - d1["groups_ms"].get(name, {"mean": 0})["mean"] for name in groups}
    blocked = [k for k, v in checks.items() if v.get("status") == "BLOCKED"]
    report = {
        "job": "T20", "status": "PARTIAL" if blocked or d1["replay_mismatch_ids"] or d2["replay_mismatch_ids"] else "DONE",
        "blocked_probes": blocked, "inputs": meta, "states_sha256": inputs, "seed": SEED,
        "states": N_STATES, "sims_per_state": N_SIMS, "profile_order": [p.name for p in league.profiles],
        "torch": str(torch.__version__), "numpy": np.__version__, "torch_threads": torch.get_num_threads(),
        "python": sys.executable, "clock": "perf_counter_ns", "device": "cpu",
        "scope": {"real_794D": False, "io": False, "full_control_step": False, "physics": False,
                  "defer": False, "commit_hysteresis": False, "temperature": 0,
                  "router": "unmodified production AZ macro search, including its 4.35 m/s cap, not aligned R7 control"},
        "method": "One paired panel, first four reused to warm up. Alternating D1/D2 order. Wall time excludes "
                  "construction, warm-up, probes and replay. Reverse-order timed replay uses exclusive nested spans. "
                  "Both NumPy RK4 aliases counted. normal_solve includes Torch flight integration. "
                  "tree_and_dispatch includes unwrapped residual work and instrumentation overhead. "
                  "Neural forward spans include policy action encoding and auxiliary heads. No overhead subtraction.",
        "d1": d1, "d2": d2, "changed_ids": diffs,
        "changed_visits_roots": sum(x["d1"]["counts"] != x["d2"]["counts"] for x in rows),
        "paired_delta_ms": stats([x["d2"]["ms"] - x["d1"]["ms"] for x in rows]),
        "top3_added_mean_instrumented_ms": sorted(inc.items(), key=lambda kv: -kv[1])[:3],
        "checks": checks, "pairs": rows}
    output = BASE/"T20"
    check_path(output)
    run = output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:12])
    report["run_id"] = run.name
    content = json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    run.mkdir(parents=True, exist_ok=False)
    target = run/"profile.json"
    with target.open("x", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps({"path": str(target), "sha256": hashlib.sha256(content.encode()).hexdigest(),
                      "status": report["status"], "d1": d1["wall_ms"], "d2": d2["wall_ms"],
                      "top3": d2["top3_by_mean_exclusive_ms"], "changed": len(diffs)}))


if __name__ == "__main__":
    main()
