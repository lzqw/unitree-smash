"""T05 CPU audit of the pinned S3 archive. No simulator or checkpoint imports."""
from pathlib import Path
import hashlib
import io
import os
import stat
import numpy as np

ROOT = Path("/home/autodrive/LZQW/experiments/eth_normal_hit")
SOURCE = ROOT / "runs/next_l41/T02/ETH-20261215-T02-v3/s3_arm_tau_qd.npz"
SOURCE_HASH = "dffabef98bebec69a58edca0f510d679c7dddb12efc4a2ac0bbdc40839587898"
NAMES = tuple("joint%d" % i for i in range(1, 7))
PHASE = ("pre_hit", "swing", "recovery", "reposition", "post_all_slots")
KM = (4.8, 4.8, 4.2, 2.4, 2.4, 1.8)
EFFORT = (30., 32., 25., 12., 12., 8.)
VELOCITY = (3.14, 3.14, 3.14, 3.92, 3.92, 3.92)
SEED = 20261215
STEP_MS = 10


def load_s3():
    for p in reversed(SOURCE.parents):
        if not stat.S_ISDIR(p.lstat().st_mode):
            raise ValueError("unsafe input directory")
    st = SOURCE.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("unsafe archive")
    with open(os.open(SOURCE, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
        if not os.path.samestat(st, os.fstat(f.fileno())):
            raise ValueError("archive changed")
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("archive SHA-256")
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        d = {k: a[k] for k in a.files}
    validate(d)
    return d


def validate(d):
    if (tuple(d["arm_joint_names"]) != NAMES or tuple(d["phase_code_names"]) != PHASE
            or float(d["arm_bus_voltage_v"]) != 24.
            or not np.array_equal(d["arm_motor_constants_nm_per_a"], np.float32(KM))):
        raise ValueError("joint, motor, voltage or phase contract")
    for k in ("tau_arm_nm", "qd_arm_rad_s"):
        a = d[k]
        if a.shape != (1310, 512, 6) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(k)
    if (np.abs(d["tau_arm_nm"]) > EFFORT).any():
        raise ValueError("unexpected applied effort")
    for k in ("episode_id", "episode_tick", "phase_code", "slot_idx", "term_mask",
              "trunc_mask", "hit_mask_raw"):
        if d[k].shape != (1310, 512):
            raise ValueError(k)
    if not np.isin(d["phase_code"], range(len(PHASE))).all():
        raise ValueError("invalid phase")
    clock = np.arange(521, 1831)
    if (not np.array_equal(clock, d["global_common_step"])
            or not np.array_equal(10 * clock, d["sim_substep_end"])):
        raise ValueError("S3 clock")
    reset = (d["term_mask"] | d["trunc_mask"])[:-1]
    ids, age = d["episode_id"], d["episode_tick"]
    if (np.any(ids[0] != 0) or np.any(age[0] != 1) or np.any(np.diff(ids, axis=0) != reset)
            or np.any(age[1:] != np.where(reset, 1, age[:-1] + 1))):
        raise ValueError("episode boundary")


def currents(tau, qd):
    t, w = (np.asarray(a, dtype=np.float64) for a in (tau, qd))
    if (t.ndim == 0 or t.shape[-1] != 6 or t.shape != w.shape
            or not np.isfinite(t).all() or not np.isfinite(w).all()):
        raise ValueError("expected finite matched six-axis arrays")
    loss = (t / KM) ** 2
    work = t * w
    signed = (loss.sum(axis=-1) + work.sum(axis=-1)) / 24.
    positive = (loss + np.maximum(work, 0.)).sum(axis=-1) / 24.
    return loss, work, dict(signed=signed, absolute=np.abs(signed), conservative=positive)


def segments(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or not ids.size:
        raise ValueError("need episode keys")
    indices = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    return list(zip(indices[:-1], indices[1:]))


def windows(a, ids):
    """Sample-mean peaks, cutting every run and window at episode boundaries."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 1 or a.shape != np.shape(ids) or not np.isfinite(a).all():
        raise ValueError("unaligned series")
    peaks = {"1": None, "10": None, "30": None, "100": None}
    longest = 0
    for start, end in segments(ids):
        y = a[start:end]
        edges = np.flatnonzero(np.diff(np.r_[0, y > 8.5, 0]))
        longest = max(longest, int(np.max(edges[1::2] - edges[::2], initial=0)))
        for n in (1, 3, 10):
            if n <= y.size:
                value = float(np.lib.stride_tricks.sliding_window_view(y, n).mean(-1).max())
                key = str(n * STEP_MS)
                peaks[key] = value if peaks[key] is None else max(value, peaks[key])
    return dict(window_mean_peak_a=peaks, longest_gt8p5_ms=longest * STEP_MS)


def stats(y):
    if not y.size:
        return {"samples": 0}
    p95, p99 = np.percentile(y, [95, 99])
    return dict(samples=int(y.size), min_a=float(y.min()), peak_a=float(y.max()),
                rms_a=float(np.sqrt(np.mean(y ** 2))), p95_a=float(p95), p99_a=float(p99),
                gt8p5_ms=int((y > 8.5).sum()) * STEP_MS,
                lt_neg8p5_ms=int((y < -8.5).sum()) * STEP_MS)


def axis(loss, work):
    pos = np.maximum(work, 0.)
    return {"loss_w": loss.tolist(), "mechanical_signed_w": work.tolist(),
            "mechanical_positive_w": pos.tolist(), "mechanical_negative_w": (work - pos).tolist(),
            "signed_axis_a": ((loss + work) / 24.).tolist(),
            "conservative_axis_a": ((loss + pos) / 24.).tolist()}


def pre_hit(hit, ids):
    """Strictly before a raw trigger, -30, -20, -10 ms, without crossing resets."""
    pre = np.zeros_like(hit, dtype=bool)
    for n in (1, 2, 3):
        pre[:-n] |= hit[n:] & (ids[n:] == ids[:-n])
    return pre


def summarize(tau, qd, phase, prior, ids):
    loss, work, series = currents(tau, qd)
    peak_i = int(series["conservative"].argmax())
    def group(m):
        v = {k: stats(a[m]) for k, a in series.items()}
        if m.any():
            v["mean_axis"] = {k: np.mean(a, axis=0).tolist()
                              for k, a in axis(loss[m], work[m]).items()}
        return v
    return dict(total={k: {**stats(a), **windows(a, ids)} for k, a in series.items()},
                mean_axis=group(np.ones(len(ids), bool))["mean_axis"],
                by_phase={ph: group(phase == j) for j, ph in enumerate(PHASE)},
                pre30=group(prior), outside_pre30=group(~prior),
                peak_offset=peak_i, peak_in_pre30=bool(prior[peak_i]),
                peak_phase=PHASE[int(phase[peak_i])], peak_axis=axis(loss[peak_i], work[peak_i]),
                velocity_over_nominal_samples=(np.abs(qd) > VELOCITY).sum(0).tolist())


def panel(d, pos):
    peaks = pos.max(0)
    top = np.lexsort((np.arange(len(peaks)), -peaks))[:8]
    rest = np.setdiff1d(np.arange(len(peaks)), top)
    random = np.random.Generator(np.random.PCG64(SEED)).choice(rest, 8, replace=False)
    for idx, h in enumerate([*top, *random]):
        i = int(pos[:, h].argmax()) if idx < 8 else 0
        ep = d["episode_id"][:, h]
        a, b = next((a, b) for a, b in segments(ep) if a <= i < b)
        yield dict(env=int(h), episode=int(ep[i]), start_tick=int(a + 1), end_tick=int(b),
                   stratum="peak" if idx < 8 else "random")


def extract(d, rows):
    keys = ("tau_arm_nm", "qd_arm_rad_s", "phase_code", "hit_mask_raw", "episode_tick")
    out = {key: [] for key in keys}
    ids = []
    for ix, row in enumerate(rows):
        h, a, b = row["env"], row["start_tick"] - 1, row["end_tick"]
        if not (0 <= h < 512 and 0 <= a < b <= 1310 and
                np.all(d["episode_id"][a:b, h] == row["episode"])):
            raise ValueError("bad episode range")
        ids.extend([ix] * (b - a))
        for key in keys:
            out[key].append(d[key][a:b, h])
    return {k: np.concatenate(v) for k, v in out.items()}, np.array(ids)


def audit(d):
    tau, qd = d["tau_arm_nm"], d["qd_arm_rad_s"]
    _, _, all_series = currents(tau, qd)
    pos = all_series["conservative"]
    rows = list(panel(d, pos))
    if len({r["env"] for r in rows}) != 16:
        raise ValueError("panel overlap")
    u, keys = extract(d, rows)
    prior = pre_hit(u["hit_mask_raw"], keys)
    def summary(mask):
        return summarize(u["tau_arm_nm"][mask], u["qd_arm_rad_s"][mask],
                         u["phase_code"][mask], prior[mask], keys[mask])
    episodes = []
    clips = []
    for index, row in enumerate(rows):
        s = summary(keys == index)
        h, t = row["env"], row["start_tick"] - 1 + s["peak_offset"]
        s.update(row, peak_tick=t + 1, peak_episode_tick=int(d["episode_tick"][t, h]),
                 hit_count=int(u["hit_mask_raw"][keys == index].sum()),
                 terminated=bool(d["term_mask"][row["end_tick"] - 1, h]))
        episodes.append(s)
        if index < 5:
            clip = []
            for j in range(max(t - 10, row["start_tick"] - 1), min(t + 11, row["end_tick"])):
                loss, work, amps = currents(tau[j, h], qd[j, h])
                clip.append(dict(tick=j+1, global_step=int(d["global_common_step"][j]),
                                 episode_tick=int(d["episode_tick"][j, h]),
                                 slot=int(d["slot_idx"][j, h]), hit=bool(d["hit_mask_raw"][j, h]),
                                 phase=PHASE[int(d["phase_code"][j, h])],
                                 tau_nm=tau[j, h].tolist(), qd_rad_s=qd[j, h].tolist(),
                                 a={k: float(v) for k, v in amps.items()}, **axis(loss, work)))
            clips.append(dict(**row, peak_tick=t+1, frames=clip))
    return dict(task="T05", source=str(SOURCE), source_sha256=SOURCE_HASH,
                selection="top eight conservative lane peaks, earliest maximum, ties by env, "
                          "then PCG64 seed 20261215 first episodes of eight other uniform lanes",
                joint_order=NAMES, km=KM, bus_v=24., dt_ms=STEP_MS,
                limitations=["100 Hz sampled simulator applied_torque proxy and recorded velocity",
                             "no substep peak, voltage sag, skill transfer or hardware inference",
                             "sample-count durations, no interpolation, right censoring retained",
                             "axis means and panel summaries are frame-weighted, enriched for peaks"],
                source_frame_checks={k: stats(a) for k, a in all_series.items()},
                panel=rows, pooled=summary(keys >= 0), episodes=episodes), clips
