"""T06-v3 paired 1 kHz per-substep leg paired-ray audit under fixed v2 arm velocity-box guard.

Compares R7 LIVE actor on S3 (new seed 203008, 8 envs x 1310 ticks = 104,800 env-substeps/arm):
- `baseline`: `arm_guard_enabled=True` (v2 velocity-box, 8.0 A plan / 8.5 A hard), `leg_guard_enabled=False` (native untouched legs).
- `projected`: `arm_guard_enabled=True` (identical v2 velocity-box), `leg_guard_enabled=True` (independent 12-axis paired-ray leg projection, 40.0 A plan / 42.0 A hard).

Strict safety & scope:
- Paired-audit mode with `--guard velocity-box --leg-guard paired-ray` ONLY (no training mode).
- Pure-CPU importable (zero Isaac/CUDA top-level imports).
- Reuses read-only `arm_guard.py`, `contract.py`, and `termination_audit.py` pure helpers.
- Strict cross-channel isolation (arm module never writes legs; leg module never writes arm).
- Fail-fast `T06AbortError` raised immediately on any refusal or post-write parity error before `orig_apply_action` / `write_data_to_sim` / `sim.step`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

E_ROOT = Path(__file__).resolve().parents[1]
if str(E_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(E_ROOT.parent))

from eth_normal_hit.next_l41 import arm_guard
from eth_normal_hit.next_l41 import termination_audit as ta

JOB_ID_EXPECTED = "ETH-20261215-T06-v3"
OFFLINE_SCHEMA_EXPECTED = "eth-normal-hit-t06-v3-offline-tests-v1"
OFFLINE_CASE_COUNT = 28
MANIFEST_SHA256_EXPECTED = "c06614185d5d0aa711af8fbd0ff2cc8d96a83667c31d911f63f097e0368c21e5"

# Leg constants (R7 exact config: hip/thigh 23.7 Nm / 30.1 rad/s; calf 35.0 Nm / 15.7 rad/s)
LEG_JOINTS_12: tuple[str, ...] = tuple(ta.EXPECTED_JOINTS_18[:12])
LEG_KM_NM_PER_A = 1.15
LEG_BUS_VOLTAGE_V = 28.0
LEG_PLAN_A = 40.0
LEG_HARD_A = 42.0
LEG_KP_F64 = 38.0
LEG_KD_F64 = 1.25
LEG_EFFORT_F32 = np.array([23.7] * 8 + [35.0] * 4, dtype=np.float32)
LEG_EFFORT_F64 = LEG_EFFORT_F32.astype(np.float64)
LEG_SPEED_F64 = np.array([30.1] * 8 + [15.7] * 4, dtype=np.float64)
LEG_ACTION_SCALE_RAD = 0.75
BMS_SUM12_LIMIT_NM = 225.0
BMS_MAX_BURST_MS = 30.0

# Arm constants (R7 + v2 velocity-box)
REF_ARM_SPEED_RAD_S = 6.0
ARM_ACTION_SCALE_RAD = 2.65
ARM_KM_F64 = np.asarray(arm_guard.KM, dtype=np.float64)
ARM_EFFORT_F64 = np.asarray(arm_guard.EFFORT, dtype=np.float64)
ARM_EFFORT_F32 = np.asarray(arm_guard.EFFORT, dtype=np.float32)
ARM_SPEED_F64 = np.asarray(arm_guard.SPEED, dtype=np.float64)
ARM_VBUS_F64 = float(arm_guard.V)
ARM_KP_F64 = float(arm_guard.KP)
ARM_KD_F64 = float(arm_guard.KD)
VBOX_RAD_S = np.array([3.50, 3.50, 3.50, 8.00, 4.25, 4.25], dtype=np.float64)
PHASE_NAMES = tuple(k for k, _ in sorted(ta.PHASE_TO_CODE.items(), key=lambda kv: kv[1]))


class T06AbortError(RuntimeError):
    """Fail-fast exception raised immediately inside hooks before any unsafe write/sim.step."""

    def __init__(self, reason: dict[str, Any]):
        self.reason = dict(reason)
        super().__init__(f"T06AbortError({reason.get('code')}): {reason}")


# ---------------------------------------------------------------------------
# Locked Input Registry (85 exact files from ETH-20261215-T06-v3 task card)
# ---------------------------------------------------------------------------

def get_locked_t06_inputs(e_root: Path = E_ROOT) -> dict[str, tuple[Path, str]]:
    e = Path(e_root)
    r = e.parents[1]
    p = e / "plan_20261215"
    n = e / "next_l41"
    t = e / "tests" / "next_l41"
    d = e / "runs" / "champion_physx_real_L41"
    q = Path("/home/autodrive/supermimic_e1_v2_recovery_scale")
    i_root = Path("/home/autodrive/Isaac/IsaacLab/source/isaaclab/isaaclab")
    a_dir = e / "runs" / "next_l41" / "T02" / "ETH-20261215-T02-v3"
    b_dir = e / "runs" / "next_l41" / "T05" / "CPU-ETH-20261215-T05-54095e4e9353035a"
    c_dir = e / "runs" / "next_l41" / "T06" / "CPU-ETH-20261215-T06-e605beaabc74df65"
    f_dir = e / "runs" / "next_l41" / "T06" / "ETH-20261215-T06-v1"
    h_dir = e / "runs" / "next_l41" / "T06" / "CPU-ETH-20261215-T06-v2-49f7d0b99a052deb"
    g_dir = e / "runs" / "next_l41" / "T06" / "ETH-20261215-T06-v2"
    x_dir = e / "runs" / "next_l41" / "T06" / "CPU-ETH-20261215-T06-v3-fd7c7d3526614c59"
    return {
        "t01_done": (p / "done" / "ETH-20261215-T01-v1.done.json", "1f715e706a17216a6b1d9ff3b6be90994a31b337aad05faac0f54bb7d47f6491"),
        "t01_manifest": (e / "runs" / "next_l41" / "T01" / "ETH-20261215-T01-v1" / "manifest.json", "4169c0bd6b1467462a7c8048493ec354c81de77f754e84b9284a205d914edddc"),
        "contract_py": (n / "contract.py", "f90b47debc96edce590895415e670859dedb65c93adb9eb97595f248a8fb66fa"),
        "live_pt": (d / "champion_physx_real_L41.pt", "3c33b0f53d286a0d5ac2b6b1642bc19b21b50c5cf32c8b6f7e7116f09d16e431"),
        "resolved_config": (d / "stage_r7" / "resolved_config.json", "ae9f7f1b356208f6570337c466b8f29af0e0909fab4e2c5d027e99d796dc0c41"),
        "eth_normal_hit_env_py": (e / "eth_normal_hit_env.py", "9acdd7bbb01d48f26926460703e0a1c652b27f241b0a7d7476bb6a102e847cc6"),
        "eval_mjx_benchmark_py": (e / "eval_mjx_benchmark.py", "078f84132331daff7d56f1959c1645cf0320b0775d373767fa46229124c678b2"),
        "measured_weights_json": (e / "assets" / "measured_weights.json", "e90488ad5bd4cda3b042ecd91dd72b954b3fcd8166803b4470f6a0b84e75d2e3"),
        "usd_overlay": (e / "assets" / "Go2_Piper_measured_calibrated.usda", "01a3d1f499b60a158d5799eedb695f7d90c72367b350030c40e5e02e035fe83d"),
        "usd_base": (r / "Go2_Piper_v2_Isaac" / "with_dock" / "measured" / "Go2_Piper_measured.usdc", "cca44221a66023d1c666bc6b8c59091a431b42feee53f324bfef9e61ce1b0d38"),
        "reset_v4_json": (r / "unitree_smash" / "configs" / "full_racket_reset_v4.json", "0d5246e0b39daabd0c0cb15f5259c7c61df455ccb191835932cc83f4886df25b"),
        "evaluation_protocol_v2_json": (q / "configs" / "evaluation_protocol_v2.json", "421497aa51eecac023c70b200e8a75ecafff01527dcf215665d5d96c1e8266a8"),
        "config_py": (e / "config.py", "ef4f7cef9724c3a659243e5b1c55227059e446234ced06e2677b47d857da5c92"),
        "models_py": (e / "models.py", "ebbc10cece0fd50ea6efa9610d926b4e91ff8039617b387614888ac2c0244ba6"),
        "rewards_py": (e / "rewards.py", "d227890382ac29e83326b7dffffa0d076a83ce6313bd3f301beb3f267861fcb9"),
        "shuttle_perception_py": (e / "shuttle_perception.py", "36cfa344d12a66de7cd9fc061c9b942f99df36b8cfa96ae8b3ce518abe5f22ba"),
        "jump_env_py": (q / "quadsmash" / "tasks" / "stand" / "jump_env.py", "03c728433d3699899609b8a483d52ee74c798fa04cad560ceb98c16765a1415d"),
        "coupled_env_py": (q / "quadsmash" / "tasks" / "stand" / "coupled_env.py", "97c3997f703a9cf62fa9bc642ca3605da26b7507982d07ef525dff007300961c"),
        "observation_contract_py": (q / "quadsmash" / "tasks" / "stand" / "observation_contract.py", "3e884b4c5d72a2f86aff74114ebf0d9ece0264ea4b9e59880375a1fcc23a5772"),
        "full_racket_v4_py": (q / "quadsmash" / "physics" / "full_racket_v4.py", "5124ef2758d3e09d510ee0ae668e45d264a46b43a20946571863d237b4ff2141"),
        "native_py": (q / "quadsmash" / "physics" / "native.py", "99d8cf53942ec535650b9c9848b5195b381f31c7f0ab3b1d232d59f4ad2e7340"),
        "actuator_pd_py": (i_root / "actuators" / "actuator_pd.py", "1d2a9b80812714f5aade3ed7bbb7c74a403ab718868aa73d187eb77173695beb"),
        "articulation_py": (i_root / "assets" / "articulation" / "articulation.py", "9cc03b85642c36c801ff9683e94b8ccc3fbef1178761338974b433dacc78ef75"),
        "direct_rl_env_py": (i_root / "envs" / "direct_rl_env.py", "52f16e81cbde14abfffcb3946b612ba9f78b3d6394e54c6f5a13af67976f6bba"),
        "t02_v3_done": (p / "done" / "ETH-20261215-T02-v3.done.json", "5c549ebd5866e10e9860b03fd7b5cbe39f16e143f4eebb3c4a6d6eba0a620f86"),
        "t02_v3_orig_md": (p / "ETH-20261215-T02-v3.md", "33770b537b337f24e80e55d35b4f6b1e982c431138c50cfc8bda7108bf9a2bd8"),
        "t02_v3_done_md": (p / "done" / "ETH-20261215-T02-v3.task.md", "33770b537b337f24e80e55d35b4f6b1e982c431138c50cfc8bda7108bf9a2bd8"),
        "termination_audit_py": (n / "termination_audit.py", "df541c5ea654200afdd879031399daf53621b94a185658fbb7461bfdde0998e6"),
        "test_termination_audit_py": (t / "test_termination_audit.py", "a49eafe405f1d2ccfb1ae1f530e53eaf97cf21afc29d81dd8cdfb368d40acb4e"),
        "t02_v3_result": (a_dir / "result.json", "7f2fd8e4db417211cc01350270e790541a21add85d1f5bb9407cdb6e2db3dd17"),
        "t02_v3_s3_npz": (a_dir / "s3_arm_tau_qd.npz", "dffabef98bebec69a58edca0f510d679c7dddb12efc4a2ac0bbdc40839587898"),
        "power_audit_py": (n / "power_audit.py", "ea1f0e4f8ec79090c66c57f4bdfaad689994cc5a6dd0d20572e6409601d1d5dd"),
        "test_power_audit_py": (t / "test_power_audit.py", "4acf2cff32d94b90a97b171d481ca18334ab4061a58bcda4fc8e85cec15aef9d"),
        "t05_tests_json": (b_dir / "tests.json", "63d218a874ef7c4d6e75da024344e59d8143c1229db6634de2974a4b7b75cae6"),
        "t05_power_audit_json": (b_dir / "power_audit.json", "77a36549999be82c4c7f6714107490b76605b20240931b76bd797339fc7e1678"),
        "t05_highest_five_json": (b_dir / "highest_five.json", "cca4a69ebac55a6565081cac23ad47b2ff69df44b65d82cab5ee2f051c85ac84"),
        "t05_crosscheck_json": (b_dir / "t02_crosscheck.json", "7c6661ec945d87130f9215871dce9d5a73a3128c1a2e33734d1ce9d6ae23e328"),
        "arm_guard_py": (n / "arm_guard.py", "6f74a268de2b4bd04b04607c2375e330ba4d76fc3f30de10db0bcc7a008d1210"),
        "test_arm_guard_py": (t / "test_arm_guard.py", "9ffff18bfa5e0c855d61c121fcb5bce5e97ef2f57561a011d2a2ed5e29823561"),
        "t06_cpu_tests_json": (c_dir / "tests.json", "ac466b120a924f1c45937846ce1c2fd0a674e01d0a22ebcd728739c849f4f664"),
        "t06_cpu_projection_json": (c_dir / "projection.json", "947d305bffc675b52cd5de1c7ecf8de93633654ca9ce836395645a1caedac480"),
        "t06_cpu_projection_npz": (c_dir / "projection_samples.npz", "9e579c06e320089874c93e5f39efa330cb741b9c303e21b1f8b15c6b4f6299b6"),
        "t06_v1_done": (p / "done" / "ETH-20261215-T06-v1.done.json", "f81cb16191a77af50ae9166d5fe9df2a11a03bf5e33e4742afba3782b77cc536"),
        "t06_v1_orig_md": (p / "ETH-20261215-T06-v1.md", "deaf7d73a896e779e874e2a39cb940e0c2cbfc161ade19730c8bfb9f7fcdbcce"),
        "t06_v1_done_md": (p / "done" / "ETH-20261215-T06-v1.task.md", "deaf7d73a896e779e874e2a39cb940e0c2cbfc161ade19730c8bfb9f7fcdbcce"),
        "t06_v1_causes": (f_dir / "causes.json", "991549573aa08f972dec1dc5cc8b5d09f7cfe8cff22d294762da7318cb43318b"),
        "t06_v1_prefixes": (f_dir / "event_prefixes.json", "41492f86fb1dacaf7579d854634c0fd1cc76c5ef14f24c243958259bbab7cdfe"),
        "t06_v1_input_sha": (f_dir / "input_sha256.json", "3ffac35ce2f1206531ec1ddb4f6ab4ef0820236b981192720ce3b8e622b74eb4"),
        "t06_v1_offline_log": (f_dir / "offline.log", "20318e9c516efe2e32962f3fd0f45c4c2c0709995f16eec76b109e754e3c0b96"),
        "t06_v1_offline_json": (f_dir / "offline_tests.json", "d5065bdbdc1dabbd06370f7240e1e0704f8caa08747849d244287bf27861abed"),
        "t06_v1_pairs": (f_dir / "pairs.json", "346a03f68c24aaf91199f02244dcaf294b3d1efc76c943bb9d187508c539c46e"),
        "t06_v1_result": (f_dir / "result.json", "547a223aa6f20f0427087116e8025186a0139270d4b420e09601751e9d9e6138"),
        "t06_v1_run_log": (f_dir / "run.log", "6af2c2fbd9e0ca31db14b7d0755d09b80615a3d5c5cc88878dc8e9160858222e"),
        "t06_v1_shots": (f_dir / "shots.jsonl", "53d034eab912bd85f837960f9ad5772b5dfd84accafe4aca8c48195b32a52267"),
        "t06_v1_source_sha": (f_dir / "source.sha256", "00ee428a85bad326fdb1aa8ff38187ba6ba4b305eb3255ba6072d75f7250c2df"),
        "t06_v1_substeps": (f_dir / "substeps.npz", "ebd91286c96cb7d37f8f97cce0bb196ae86c092d6b9e333e76708c7fa25d61fa"),
        "t06_v1_term_events": (f_dir / "term_events.jsonl", "9ad5a578520aa420fc31285d3f0a9ff9a8e997378161d9b9de9d02630d4de6f9"),
        "t06_v1_ticks": (f_dir / "ticks.jsonl", "edbbe15cede697fb7f50b5f715acc36c8561c6e1895c4da3f62910f1069eb612"),
        "t06_v2_cpu_v1_verify": (h_dir / "v1_verification.json", "0224d07f183c0491a39964afb6757c176df22e0561f15c54b34fdbfc688be6ab"),
        "t06_v2_cpu_counterfactual": (h_dir / "counterfactual.json", "deacbdbb15355636f86a61274bb12076ffa05a9b38d5812f02453c4b9fdb0caa"),
        "t06_v2_cpu_parity_npz": (h_dir / "parity_vectors.npz", "e69fd1cf0d093fff44cb0e692ed58254ae67ca4b22cb3cd5602f7093b74f590b"),
        "t06_v1_snap_constrained": (h_dir / "v1_constrained_train.py.txt", "2494e06612c123c9dd524481e0dd4e618a0dde2151333c3e8e04f9edb807557a"),
        "t06_v1_snap_test": (h_dir / "v1_test_constrained_train.py.txt", "ad08d191316fb4cbf7df468e487a9ea92bebfd5b7a9bcc1dcf2ee24e58ca8030"),
        # 22 additional locked inputs for T06-v3
        "t06_v2_done": (p / "done" / "ETH-20261215-T06-v2.done.json", "0dcfa25e759758bc47770ec9e4558fb704bd03a23f91a6b0241e708a0add7e42"),
        "t06_v2_orig_md": (p / "ETH-20261215-T06-v2.md", "3e9bda54d67b87acb211269a5f95b5e1b49e564828f8070bafd2e3e1a1ca8c28"),
        "t06_v2_done_md": (p / "done" / "ETH-20261215-T06-v2.task.md", "3e9bda54d67b87acb211269a5f95b5e1b49e564828f8070bafd2e3e1a1ca8c28"),
        "t06_v2_causes": (g_dir / "causes.json", "2011aaf86cc0bb4663f7ec2ba5fda0b689a6ad1a3813d3bcd7af1e3713ab809d"),
        "t06_v2_prefixes": (g_dir / "event_prefixes.json", "5816878d0791c4b6a1c43e6fe347ec0bc46830413858aa8c629a1fb913e7f1bf"),
        "t06_v2_input_sha": (g_dir / "input_sha256.json", "393fef6ebdb51a0fc41404305e9fc30ca6a5275e9fdad7b9da461d9cc87df8df"),
        "t06_v2_offline_log": (g_dir / "offline.log", "0570b5f48aa00d450ab83184fe6dd10a9e2d8d844524b9abfbd790bef54a9def"),
        "t06_v2_offline_json": (g_dir / "offline_tests.json", "959d695ec07ddd1e7e1ce04443409bea3063c8505c551306a2c9e67df7047d6d"),
        "t06_v2_pairs": (g_dir / "pairs.json", "6719636d6b879561e6436c437bc2f62daa90670325b688de2918de57a9f7eae4"),
        "t06_v2_result": (g_dir / "result.json", "1da537eaad38f408bc3b5710c81f07b25bc258cf76a64eb1ec9e046968e5576c"),
        "t06_v2_run_log": (g_dir / "run.log", "35b6a93983fc87a36367d417b5282bde0b6b14930bec4520a1877d4012b4fc0a"),
        "t06_v2_shots": (g_dir / "shots.jsonl", "a3e87f34d7bd19e6e0a702db41dfb5fbcb23d25ed5f36a536afbf1c568f9b4a1"),
        "t06_v2_source_sha": (g_dir / "source.sha256", "b18aabd46c41ae0294ce1552c208f4dbffdd9e626295b057e7e1553c2e2cd078"),
        "t06_v2_substeps": (g_dir / "substeps.npz", "105461565f50b318b96032cab0bcadddc8853accd40e7d61befe74300a07238f"),
        "t06_v2_term_events": (g_dir / "term_events.jsonl", "cf96cf60bf11d3250fafd489bc48d39570c2614a0872d4d95775d06790419567"),
        "t06_v2_ticks": (g_dir / "ticks.jsonl", "377fedc2c5cf5eca4a48f98e77f022522782c9a7d12bf5d5b54588eefbba065a"),
        "t02_v3_prefixes": (a_dir / "event_prefixes.json", "d8ee4a90a02a8b9edb50a2c8f4fd9613b3ba92a88f154dc7b59e6fdacbc7f8bb"),
        "t06_v3_cpu_v2_verify": (x_dir / "v2_verification.json", "54da1749d68ff1169ce74c1f328b77078f4d56234aaa630d953e8b00242c0c6f"),
        "t06_v3_cpu_leg_precheck": (x_dir / "leg_precheck.json", "890405bc95e82f7384c1e5e37375df11bdccfcf8727aedaa8c478c8fdf4c72ec"),
        "t06_v3_cpu_leg_vectors": (x_dir / "leg_vectors.npz", "8d3363ab691661e359f51f7ad1cd84443c382033a06b38677bec9e21ae3361ef"),
        "t06_v2_snap_constrained": (x_dir / "v2_constrained_train.py.txt", "90353508f6036d6fea612a54af43f707722662e60da9a2df23c6f38e362573a9"),
        "t06_v2_snap_test": (x_dir / "v2_test_constrained_train.py.txt", "76a4f7de71c3d30ea1ebef2100095955a7f41f4ea47de71e98fa6ec555bac402"),
    }


def check_lexical_path_safe(path: Path | str) -> None:
    s = str(path)
    if ".." in Path(s).parts:
        raise ValueError(f"Path traversal rejected: {s}")
    ta._check_lexical_safe(Path(s))


def verify_regular_single_link_sha256(
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    p = Path(path)
    check_lexical_path_safe(p)
    cur = Path("/")
    for part in p.parts[1:]:
        cur = cur / part
        st_part = os.lstat(cur)
        if stat.S_ISLNK(st_part.st_mode):
            raise ValueError(f"Symlink rejected along path: {cur}")
    st = os.lstat(p)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Non-regular file rejected: {p}")
    if st.st_nlink != 1:
        raise ValueError(f"Multi-hardlink file (nlink={st.st_nlink}) rejected: {p}")
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fst = os.fstat(fd)
        if not os.path.samestat(st, fst):
            raise ValueError(f"TOCTOU stat mismatch: {p}")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read()
    finally:
        if fd >= 0:
            os.close(fd)
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {p}: got={sha} expected={expected_sha256}")
    return {"path": str(p), "size_bytes": len(raw), "sha256": sha, "nlink": st.st_nlink}


def verify_all_locked_t06_inputs(e_root: Path = E_ROOT) -> dict[str, dict[str, Any]]:
    locked = get_locked_t06_inputs(e_root)
    return {k: verify_regular_single_link_sha256(path, expected_sha256=exp) for k, (path, exp) in locked.items()}


# ---------------------------------------------------------------------------
# Pure-CPU Arm & Leg Currents, v1/v2 Arm Guards & v3 Leg Paired-Ray Guard
# ---------------------------------------------------------------------------

def compute_arm_currents_three_ways(
    tau_6: np.ndarray,
    qd_6: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(tau_6, dtype=np.float64)
    w = np.asarray(qd_6, dtype=np.float64)
    if t.ndim == 0 or t.shape[-1] != 6 or t.shape != w.shape:
        raise ValueError(f"Expected matched (..., 6) arrays, got {t.shape} and {w.shape}")
    if not (np.isfinite(t).all() and np.isfinite(w).all()):
        raise ValueError("Non-finite tau or qd in arm current computation")
    loss_w = np.square(t / ARM_KM_F64)
    mech_w = t * w
    signed_a = (loss_w.sum(axis=-1) + mech_w.sum(axis=-1)) / ARM_VBUS_F64
    abs_a = np.abs(signed_a)
    cons_a = (loss_w + np.maximum(mech_w, 0.0)).sum(axis=-1) / ARM_VBUS_F64
    return signed_a, abs_a, cons_a, loss_w, mech_w


def compute_leg_currents_three_ways(
    tau_12: np.ndarray,
    qd_12: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 12-axis leg signed, absolute, conservative, bound B=max(C, Nneg), loss_w, mech_w in float64."""
    t = np.asarray(tau_12, dtype=np.float64)
    w = np.asarray(qd_12, dtype=np.float64)
    if t.ndim == 0 or t.shape[-1] != 12 or t.shape != w.shape:
        raise ValueError(f"Expected matched (..., 12) arrays, got {t.shape} and {w.shape}")
    if not (np.isfinite(t).all() and np.isfinite(w).all()):
        raise ValueError("Non-finite tau or qd in leg current computation")
    loss_w = np.square(t / LEG_KM_NM_PER_A)
    mech_w = t * w
    pos_w = np.maximum(mech_w, 0.0)
    neg_w = np.maximum(-mech_w, 0.0)
    cons_a = (loss_w.sum(axis=-1) + pos_w.sum(axis=-1)) / LEG_BUS_VOLTAGE_V
    nneg_a = neg_w.sum(axis=-1) / LEG_BUS_VOLTAGE_V
    signed_a = cons_a - nneg_a
    abs_a = np.abs(signed_a)
    bound_b = np.maximum(cons_a, nneg_a)
    return signed_a, abs_a, cons_a, bound_b, loss_w, mech_w


def compute_velocity_box_bound_a(tau_6: np.ndarray, u_6: np.ndarray) -> np.ndarray:
    t = np.asarray(tau_6, dtype=np.float64)
    u = np.asarray(u_6, dtype=np.float64)
    if t.ndim == 0 or t.shape[-1] != 6 or t.shape != u.shape:
        raise ValueError("Expected matched (..., 6) arrays for velocity-box bound")
    if not (np.isfinite(t).all() and np.isfinite(u).all()) or np.any(u < 0.0):
        raise ValueError("Invalid tau or negative/non-finite U")
    return np.sum(np.square(t / ARM_KM_F64) + np.abs(t) * u, axis=-1) / ARM_VBUS_F64


def compute_projected_arm_command_checked(
    q_request_f32: np.ndarray,
    q_pre_f32: np.ndarray,
    qd_pre_f32: np.ndarray,
    q_min_f32: np.ndarray,
    q_max_f32: np.ndarray,
    *,
    joint_names: tuple[str, ...] | list[str],
    plan_a: float = float(arm_guard.PLAN_A),
    hard_a: float = float(arm_guard.HARD_A),
    previous: np.ndarray | None = None,
    max_delta_rad: np.ndarray | float | None = None,
) -> dict[str, Any]:
    """Preserved v1 arm guard check (used as independent pre-check refusal gate ONLY; never chained)."""
    if abs(float(plan_a) - float(arm_guard.PLAN_A)) > 1e-12 or abs(float(hard_a) - float(arm_guard.HARD_A)) > 1e-12:
        raise ValueError(f"Unsupported plan_a/hard_a ({plan_a}/{hard_a})")
    if tuple(joint_names) != arm_guard.JOINTS:
        raise ValueError(f"Six-axis joint order mismatch: {tuple(joint_names)} != {arm_guard.JOINTS}")

    req32 = np.asarray(q_request_f32, dtype=np.float32)
    q32 = np.asarray(q_pre_f32, dtype=np.float32)
    qd32 = np.asarray(qd_pre_f32, dtype=np.float32)
    qmin32 = np.asarray(q_min_f32, dtype=np.float32)
    qmax32 = np.asarray(q_max_f32, dtype=np.float32)

    out = arm_guard.command(
        req32.astype(np.float64),
        q32.astype(np.float64),
        qd32.astype(np.float64),
        qmin32.astype(np.float64),
        qmax32.astype(np.float64),
        joint_names=tuple(joint_names),
        previous=None if previous is None else np.asarray(previous, dtype=np.float64),
        max_delta_rad=max_delta_rad,
    )

    q_send_f32 = np.asarray(out["q_send"], dtype=np.float32)
    if not np.isfinite(q_send_f32).all():
        raise arm_guard.Infeasible("non-finite float32 q_send", ~np.isfinite(q_send_f32).all(axis=-1))

    lo_b = np.broadcast_to(qmin32, q_send_f32.shape)
    hi_b = np.broadcast_to(qmax32, q_send_f32.shape)
    if previous is not None:
        prev64 = np.asarray(previous, dtype=np.float64)
        span64 = np.broadcast_to(np.asarray(max_delta_rad, dtype=np.float64), q_send_f32.shape)
        eff_lo = np.maximum(lo_b.astype(np.float64), prev64 - span64)
        eff_hi = np.minimum(hi_b.astype(np.float64), prev64 + span64)
        out_of_dom = ((q_send_f32.astype(np.float64) < eff_lo - 1e-6) | (q_send_f32.astype(np.float64) > eff_hi + 1e-6)).any(axis=-1)
    else:
        out_of_dom = ((q_send_f32 < lo_b) | (q_send_f32 > hi_b)).any(axis=-1)
    if np.any(out_of_dom):
        raise arm_guard.Infeasible("float32 q_send outside admissible joint domain", out_of_dom)

    tau_f32_check = np.clip(
        ARM_KP_F64 * (q_send_f32.astype(np.float64) - q32.astype(np.float64)) - ARM_KD_F64 * qd32.astype(np.float64),
        -ARM_EFFORT_F64,
        ARM_EFFORT_F64,
    )
    signed_a, abs_a, cons_a, _, _ = compute_arm_currents_three_ways(tau_f32_check, qd32.astype(np.float64))
    bad_curr = (~np.isfinite(cons_a)) | (~np.isfinite(abs_a)) | (cons_a > float(plan_a)) | (abs_a > float(hard_a))
    if np.any(bad_curr):
        raise arm_guard.Infeasible("float32 roundtrip current exceeds 8.0 A plan or 8.5 A hard bound", bad_curr)

    return {
        "q_send_f32": q_send_f32,
        "tau_requested_f64": out["tau_requested"],
        "tau_planned_f64": out["tau_planned"],
        "tau_f32_recheck_f64": tau_f32_check,
        "planned_a_f64": out["planned_a"],
        "recheck_signed_a": signed_a,
        "recheck_abs_a": abs_a,
        "recheck_conservative_a": cons_a,
        "alpha": out["alpha"],
        "power_limited": out["power_limited"],
        "position_limited": out["position_limited"],
        "velocity_excess": out["velocity_excess"],
    }


def compute_velocity_box_arm_command_checked(
    q_request_f32: np.ndarray,
    q_pre_f32: np.ndarray,
    qd_pre_f32: np.ndarray,
    q_min_f32: np.ndarray,
    q_max_f32: np.ndarray,
    *,
    joint_names: tuple[str, ...] | list[str],
    plan_a: float = float(arm_guard.PLAN_A),
    hard_a: float = float(arm_guard.HARD_A),
    vbox_rad_s: np.ndarray = VBOX_RAD_S,
    previous: np.ndarray | None = None,
    max_delta_rad: np.ndarray | None = None,
) -> dict[str, Any]:
    """Causal v2 velocity-box arm guard using read-only `arm_guard.project` + dual float32/float64 PD check."""
    if abs(float(plan_a) - float(arm_guard.PLAN_A)) > 1e-12 or abs(float(hard_a) - float(arm_guard.HARD_A)) > 1e-12:
        raise ValueError(f"Unsupported plan_a/hard_a ({plan_a}/{hard_a})")
    if tuple(joint_names) != arm_guard.JOINTS:
        raise ValueError(f"Six-axis joint order mismatch: {tuple(joint_names)} != {arm_guard.JOINTS}")

    req32 = np.asarray(q_request_f32, dtype=np.float32)
    q32 = np.asarray(q_pre_f32, dtype=np.float32)
    qd32 = np.asarray(qd_pre_f32, dtype=np.float32)
    qmin32 = np.asarray(q_min_f32, dtype=np.float32)
    qmax32 = np.asarray(q_max_f32, dtype=np.float32)
    vbox64 = np.asarray(vbox_rad_s, dtype=np.float64)

    for arr, name in ((req32, "q_request"), (q32, "q_pre"), (qd32, "qd_pre"), (qmin32, "q_min"), (qmax32, "q_max"), (vbox64, "vbox")):
        if arr.ndim == 0 or arr.shape[-1] != 6 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid shape or non-finite input: {name}")
    if req32.shape != q32.shape or req32.shape != qd32.shape or vbox64.shape != (6,) or np.any(vbox64 < 0.0):
        raise ValueError("Mismatched six-axis shapes or negative vbox")

    req64 = req32.astype(np.float64)
    q64 = q32.astype(np.float64)
    v64 = qd32.astype(np.float64)
    lo_q = np.broadcast_to(qmin32.astype(np.float64), req64.shape)
    hi_q = np.broadcast_to(qmax32.astype(np.float64), req64.shape)

    if (previous is None) != (max_delta_rad is None):
        raise ValueError("history and max_delta_rad must be paired")
    if previous is not None:
        prev64 = np.asarray(previous, dtype=np.float64)
        span64 = np.broadcast_to(np.asarray(max_delta_rad, dtype=np.float64), req64.shape)
        if prev64.shape != req64.shape or not (np.isfinite(prev64).all() and np.isfinite(span64).all()) or np.any(span64 < 0.0):
            raise ValueError("Invalid previous or max_delta_rad")
        lo_q = np.maximum(lo_q, prev64 - span64)
        hi_q = np.minimum(hi_q, prev64 + span64)

    empty = (lo_q > hi_q).any(axis=-1)
    if np.any(empty):
        raise arm_guard.Infeasible("empty position or rate interval", empty)

    def _pd64(y: np.ndarray) -> np.ndarray:
        return np.clip(ARM_KP_F64 * (y - q64) - ARM_KD_F64 * v64, -ARM_EFFORT_F64, ARM_EFFORT_F64)

    bounded = np.clip(req64, lo_q, hi_q)
    lo_tau = _pd64(lo_q)
    hi_tau = _pd64(hi_q)
    t_req = _pd64(bounded)
    u64 = np.maximum(np.abs(v64), vbox64)
    b_req = compute_velocity_box_bound_a(t_req, u64)
    active = b_req > float(plan_a)

    alloc = arm_guard.project(
        t_req,
        np.copysign(u64, t_req),
        lower=lo_tau,
        upper=hi_tau,
        budget_a=np.where(active, float(plan_a) - 0.0001, float(plan_a)),
    )
    proj_tau = np.where(active[..., None], alloc["tau"], t_req)
    inv_q = q64 + (proj_tau + ARM_KD_F64 * v64) / ARM_KP_F64
    sent64 = np.where(proj_tau != t_req, np.clip(inv_q, lo_q, hi_q), bounded)
    q_send_f32 = sent64.astype(np.float32)

    if not np.isfinite(q_send_f32).all():
        raise arm_guard.Infeasible("non-finite float32 q_send", ~np.isfinite(q_send_f32).all(axis=-1))
    if previous is None:
        out_dom = ((q_send_f32 < np.broadcast_to(qmin32, q_send_f32.shape)) | (q_send_f32 > np.broadcast_to(qmax32, q_send_f32.shape))).any(axis=-1)
    else:
        out_dom = ((q_send_f32.astype(np.float64) < lo_q - 1e-6) | (q_send_f32.astype(np.float64) > hi_q + 1e-6)).any(axis=-1)
    if np.any(out_dom):
        raise arm_guard.Infeasible("float32 q_send outside admissible joint domain", out_dom)

    tau_f32 = np.clip(
        np.float32(ARM_KP_F64) * (q_send_f32 - q32) - np.float32(ARM_KD_F64) * qd32,
        -ARM_EFFORT_F32,
        ARM_EFFORT_F32,
    )
    b_send_f32 = compute_velocity_box_bound_a(tau_f32.astype(np.float64), u64)
    sig_f32, abs_f32, cons_f32, _, _ = compute_arm_currents_three_ways(tau_f32.astype(np.float64), v64)

    tau_f64 = _pd64(q_send_f32.astype(np.float64))
    b_send_f64 = compute_velocity_box_bound_a(tau_f64, u64)
    sig_f64, abs_f64, cons_f64, _, _ = compute_arm_currents_three_ways(tau_f64, v64)

    bad = (
        (~np.isfinite(b_send_f32)) | (~np.isfinite(b_send_f64))
        | (b_send_f32 > float(plan_a)) | (b_send_f64 > float(plan_a))
        | (cons_f32 > float(plan_a)) | (cons_f64 > float(plan_a))
        | (abs_f32 > float(hard_a)) | (abs_f64 > float(hard_a))
    )
    if np.any(bad):
        raise arm_guard.Infeasible("dual float32/float64 PD recheck failed (B>8.0, cons>8.0, or abs>8.5)", bad)

    return {
        "q_send_f32": q_send_f32,
        "tau_f32": tau_f32,
        "tau_f64": tau_f64,
        "U": u64,
        "B_req_a": b_req,
        "B_send_f32_a": b_send_f32,
        "B_send_f64_a": b_send_f64,
        "pre_signed_f32_a": sig_f32,
        "pre_abs_f32_a": abs_f32,
        "pre_cons_f32_a": cons_f32,
        "pre_signed_f64_a": sig_f64,
        "pre_abs_f64_a": abs_f64,
        "pre_cons_f64_a": cons_f64,
        "alpha": np.where(active, alloc["alpha"], 1.0),
        "active": active,
        "anchor": alloc["anchor"],
        "velocity_excess": np.abs(v64) > ARM_SPEED_F64,
    }


def compute_leg_paired_ray_command_checked(
    q_request_f32: np.ndarray,
    q_pre_f32: np.ndarray,
    qd_pre_f32: np.ndarray,
    q_min_f32: np.ndarray,
    q_max_f32: np.ndarray,
    *,
    joint_names: tuple[str, ...] | list[str],
    leg_plan_a: float = LEG_PLAN_A,
    leg_hard_a: float = LEG_HARD_A,
) -> dict[str, Any]:
    """Independent 12-axis leg paired-ray projection (40.0 A plan with 39.9999 A interior, 42.0 A hard).

    Strictly refuses invalid/out-of-domain q_request, empty domain, infeasible anchor, or failed
    dual float32/float64 PD pre-write verification (no silent clamping of original request, no fallback).
    """
    if abs(float(leg_plan_a) - LEG_PLAN_A) > 1e-12 or abs(float(leg_hard_a) - LEG_HARD_A) > 1e-12:
        raise ValueError(f"Unsupported leg_plan_a/leg_hard_a ({leg_plan_a}/{leg_hard_a}); locked to 40.0/42.0")
    if tuple(joint_names) != LEG_JOINTS_12:
        raise ValueError(f"Twelve-axis leg joint order mismatch: {tuple(joint_names)} != {LEG_JOINTS_12}")

    req32 = np.asarray(q_request_f32, dtype=np.float32)
    q32 = np.asarray(q_pre_f32, dtype=np.float32)
    qd32 = np.asarray(qd_pre_f32, dtype=np.float32)
    qmin32 = np.asarray(q_min_f32, dtype=np.float32)
    qmax32 = np.asarray(q_max_f32, dtype=np.float32)

    for arr, name in ((req32, "q_request"), (q32, "q_pre"), (qd32, "qd_pre"), (qmin32, "q_min"), (qmax32, "q_max")):
        if arr.ndim == 0 or arr.shape[-1] != 12 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid shape or non-finite leg input: {name}")
    if req32.shape != q32.shape or req32.shape != qd32.shape:
        raise ValueError("Mismatched 12-axis leg shapes")

    lo32 = np.broadcast_to(qmin32, req32.shape)
    hi32 = np.broadcast_to(qmax32, req32.shape)
    empty = (lo32 > hi32).any(axis=-1)
    if np.any(empty):
        raise arm_guard.Infeasible("empty leg position interval", empty)

    # R7 executed request MUST already be in admissible domain (refuse rather than silently alter!).
    req_oob = ((req32 < lo32) | (req32 > hi32)).any(axis=-1)
    if np.any(req_oob):
        raise arm_guard.Infeasible("leg q_request outside admissible domain", req_oob)

    req64 = req32.astype(np.float64)
    q64 = q32.astype(np.float64)
    v64 = qd32.astype(np.float64)
    lo64 = lo32.astype(np.float64)
    hi64 = hi32.astype(np.float64)

    def _pd64(y: np.ndarray) -> np.ndarray:
        return np.clip(LEG_KP_F64 * (y - q64) - LEG_KD_F64 * v64, -LEG_EFFORT_F64, LEG_EFFORT_F64)

    def _bound_b(tau: np.ndarray) -> np.ndarray:
        _, _, _, b_val, _, _ = compute_leg_currents_three_ways(tau, v64)
        return b_val

    lo_tau = _pd64(lo64)
    hi_tau = _pd64(hi64)
    t_req = _pd64(req64)
    anc = np.clip(0.0, lo_tau, hi_tau)
    d = t_req - anc

    b_req = _bound_b(t_req)
    active = b_req > float(leg_plan_a)

    inner_a = float(leg_plan_a) - 0.0001
    w_inner = LEG_BUS_VOLTAGE_V * inner_a
    l_z = np.sum(np.square(anc / LEG_KM_NM_PER_A), axis=-1)
    pp_z = np.sum(np.maximum(anc * v64, 0.0), axis=-1)
    pn_z = np.sum(np.maximum(-anc * v64, 0.0), axis=-1)
    c = w_inner - l_z - pp_z
    e = w_inner - pn_z

    # Where active, anchor MUST be feasible for the 39.9999 A interior budget; also globally check anchor <= 40.0 A!
    anc_bad = (active & ((c < 0.0) | (e < 0.0))) | (_bound_b(anc) > float(leg_plan_a))
    if np.any(anc_bad):
        raise arm_guard.Infeasible("leg anchor power exceeds budget", anc_bad)

    a = np.sum(np.square(d / LEG_KM_NM_PER_A), axis=-1)
    b = np.sum(2.0 * (anc * d) / (LEG_KM_NM_PER_A ** 2) + np.maximum(d * v64, 0.0), axis=-1)
    f = np.sum(np.maximum(-d * v64, 0.0), axis=-1)

    c_safe = np.maximum(c, 0.0)
    e_safe = np.maximum(e, 0.0)
    disc = np.maximum(b * b + 4.0 * a * c_safe, 0.0)
    den = b + np.sqrt(disc)
    # Quadratic constraint a*x^2 + b*x <= c:
    # if a==0 & b==0 -> 1.0; else if c==0 & (a>0 or b>0) -> 0.0; else 2c / (b + sqrt(b^2 + 4ac))
    alpha_q = np.where(
        (a == 0.0) & (b == 0.0),
        1.0,
        np.where(
            c_safe == 0.0,
            0.0,
            np.divide(2.0 * c_safe, den, out=np.zeros_like(c_safe), where=den > 0.0),
        ),
    )
    # Linear regen constraint f*x <= e (ignored when f == 0)
    alpha_r = np.where(f > 0.0, np.divide(e_safe, f, out=np.ones_like(e_safe), where=f > 0.0), 1.0)
    alpha = np.where(active, np.clip(np.minimum(1.0, np.minimum(alpha_q, alpha_r)), 0.0, 1.0), 1.0)

    def _interp(x: np.ndarray) -> np.ndarray:
        return np.where(active[..., None], np.clip(anc + x[..., None] * d, lo_tau, hi_tau), t_req)

    proj_tau = _interp(alpha)
    for _ in range(8):
        over_in = active & (_bound_b(proj_tau) > inner_a)
        if not np.any(over_in):
            break
        alpha = np.where(over_in, np.nextafter(alpha, 0.0), alpha)
        proj_tau = _interp(alpha)
    still_over = active & (_bound_b(proj_tau) > inner_a)
    if np.any(still_over):
        raise arm_guard.Infeasible("leg floating-point interior budget retreat failed", still_over)

    # Invert ONLY on axes whose torque changed; unchanged axes keep original req64 verbatim!
    inv_q = q64 + (proj_tau + LEG_KD_F64 * v64) / LEG_KP_F64
    sent64 = np.where(proj_tau != t_req, np.clip(inv_q, lo64, hi64), req64)
    q_send_f32 = sent64.astype(np.float32)

    if not np.isfinite(q_send_f32).all():
        raise arm_guard.Infeasible("non-finite float32 leg q_send", ~np.isfinite(q_send_f32).all(axis=-1))
    out_dom = ((q_send_f32 < lo32) | (q_send_f32 > hi32)).any(axis=-1)
    if np.any(out_dom):
        raise arm_guard.Infeasible("float32 leg q_send outside admissible domain", out_dom)

    # Dual independent float32 & float64 PD recheck on serialized float32 target!
    tau_f32 = np.clip(
        np.float32(LEG_KP_F64) * (q_send_f32 - q32) - np.float32(LEG_KD_F64) * qd32,
        -LEG_EFFORT_F32,
        LEG_EFFORT_F32,
    )
    sig_f32, abs_f32, cons_f32, b_f32, _, _ = compute_leg_currents_three_ways(tau_f32.astype(np.float64), v64)

    tau_f64 = _pd64(q_send_f32.astype(np.float64))
    sig_f64, abs_f64, cons_f64, b_f64, _, _ = compute_leg_currents_three_ways(tau_f64, v64)

    bad = (
        (~np.isfinite(b_f32)) | (~np.isfinite(b_f64))
        | (b_f32 > float(leg_plan_a)) | (b_f64 > float(leg_plan_a))
        | (abs_f32 > float(leg_hard_a)) | (abs_f64 > float(leg_hard_a))
    )
    if np.any(bad):
        raise arm_guard.Infeasible("leg dual float32/float64 PD recheck failed (B>40 or |I|>42)", bad)

    return {
        "q_send_f32": q_send_f32,
        "tau_f32": tau_f32,
        "tau_f64": tau_f64,
        "B_req_a": b_req,
        "B_send_f32_a": b_f32,
        "B_send_f64_a": b_f64,
        "pre_signed_f32_a": sig_f32,
        "pre_abs_f32_a": abs_f32,
        "pre_cons_f32_a": cons_f32,
        "pre_signed_f64_a": sig_f64,
        "pre_abs_f64_a": abs_f64,
        "pre_cons_f64_a": cons_f64,
        "alpha": alpha,
        "active": active,
        "anchor": anc,
        "velocity_excess": np.abs(v64) > LEG_SPEED_F64,
    }


def guard_pre_apply_dispatch(
    *,
    arm_name: str,
    arm_guard_enabled: bool,
    leg_guard_enabled: bool,
    local_tick: int,
    substep_in_tick: int,
    q_req_arm_f32: np.ndarray,
    q_pre_arm_f32: np.ndarray,
    qd_pre_arm_f32: np.ndarray,
    q_min_arm_f32: np.ndarray,
    q_max_arm_f32: np.ndarray,
    arm_joint_names: tuple[str, ...],
    q_req_leg_f32: np.ndarray,
    q_pre_leg_f32: np.ndarray,
    qd_pre_leg_f32: np.ndarray,
    q_min_leg_f32: np.ndarray,
    q_max_leg_f32: np.ndarray,
    leg_joint_names: tuple[str, ...],
    arm_plan_a: float = 8.0,
    arm_hard_a: float = 8.5,
    leg_plan_a: float = 40.0,
    leg_hard_a: float = 42.0,
    prior_error: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail-fast dual-channel pre-apply dispatcher.

    Both arm and leg computations/verifications MUST succeed before returning; on any refusal,
    raises `T06AbortError` immediately so `orig_apply_action`, `write_data_to_sim`, and `sim.step`
    are called ZERO times!
    """
    if prior_error is not None:
        raise T06AbortError(prior_error)
    if not arm_guard_enabled:
        raise T06AbortError({"code": "ERR_ARM_GUARD_DISABLED_FORBIDDEN_IN_V3", "arm": arm_name, "local_tick": int(local_tick)})

    # Channel 1: Arm (ALWAYS enabled on both baseline & projected in T06-v3!)
    # Step 1a: Independent v1 pre-check on ORIGINAL arm request (never chained!)
    try:
        _v1_chk = compute_projected_arm_command_checked(
            q_req_arm_f32, q_pre_arm_f32, qd_pre_arm_f32, q_min_arm_f32, q_max_arm_f32,
            joint_names=arm_joint_names, plan_a=arm_plan_a, hard_a=arm_hard_a,
        )
    except Exception as exc:
        raise T06AbortError(
            {
                "code": "ERR_V1_PRECHECK_REFUSED",
                "arm": arm_name,
                "local_tick": int(local_tick),
                "substep_in_tick": int(substep_in_tick),
                "detail": str(exc),
                "q_req_arm_f32": q_req_arm_f32.tolist(),
                "q_pre_arm_f32": q_pre_arm_f32.tolist(),
                "qd_pre_arm_f32": qd_pre_arm_f32.tolist(),
            }
        ) from exc

    # Step 1b: Independent v2 velocity-box arm projection from ORIGINAL arm request
    try:
        arm_out = compute_velocity_box_arm_command_checked(
            q_req_arm_f32, q_pre_arm_f32, qd_pre_arm_f32, q_min_arm_f32, q_max_arm_f32,
            joint_names=arm_joint_names, plan_a=arm_plan_a, hard_a=arm_hard_a, vbox_rad_s=VBOX_RAD_S,
        )
    except Exception as exc:
        raise T06AbortError(
            {
                "code": "ERR_VELOCITY_BOX_PREWRITE_REFUSED",
                "arm": arm_name,
                "local_tick": int(local_tick),
                "substep_in_tick": int(substep_in_tick),
                "detail": str(exc),
                "q_req_arm_f32": q_req_arm_f32.tolist(),
                "q_pre_arm_f32": q_pre_arm_f32.tolist(),
                "qd_pre_arm_f32": qd_pre_arm_f32.tolist(),
            }
        ) from exc

    # Channel 2: Leg (native pass-through on baseline; independent 12-axis paired-ray on projected!)
    if leg_guard_enabled:
        try:
            leg_out = compute_leg_paired_ray_command_checked(
                q_req_leg_f32, q_pre_leg_f32, qd_pre_leg_f32, q_min_leg_f32, q_max_leg_f32,
                joint_names=leg_joint_names, leg_plan_a=leg_plan_a, leg_hard_a=leg_hard_a,
            )
        except Exception as exc:
            raise T06AbortError(
                {
                    "code": "ERR_LEG_PAIRED_RAY_PREWRITE_REFUSED",
                    "arm": arm_name,
                    "local_tick": int(local_tick),
                    "substep_in_tick": int(substep_in_tick),
                    "detail": str(exc),
                    "q_req_leg_f32": q_req_leg_f32.tolist(),
                    "q_pre_leg_f32": q_pre_leg_f32.tolist(),
                    "qd_pre_leg_f32": qd_pre_leg_f32.tolist(),
                }
            ) from exc
    else:
        tau_f32 = np.clip(
            np.float32(LEG_KP_F64) * (q_req_leg_f32 - q_pre_leg_f32) - np.float32(LEG_KD_F64) * qd_pre_leg_f32,
            -LEG_EFFORT_F32,
            LEG_EFFORT_F32,
        )
        tau_f64 = np.clip(
            LEG_KP_F64 * (q_req_leg_f32.astype(np.float64) - q_pre_leg_f32.astype(np.float64)) - LEG_KD_F64 * qd_pre_leg_f32.astype(np.float64),
            -LEG_EFFORT_F64,
            LEG_EFFORT_F64,
        )
        _, _, _, b_f32, _, _ = compute_leg_currents_three_ways(tau_f32.astype(np.float64), qd_pre_leg_f32.astype(np.float64))
        _, _, _, b_f64, _, _ = compute_leg_currents_three_ways(tau_f64, qd_pre_leg_f32.astype(np.float64))
        leg_out = {
            "q_send_f32": q_req_leg_f32,
            "tau_f32": tau_f32,
            "tau_f64": tau_f64,
            "B_req_a": b_f64,
            "B_send_f32_a": b_f32,
            "B_send_f64_a": b_f64,
            "alpha": np.ones((q_req_leg_f32.shape[0],), dtype=np.float64),
            "active": np.zeros((q_req_leg_f32.shape[0],), dtype=np.bool_),
        }

    return arm_out, leg_out


def guard_post_write_verify(
    *,
    arm_name: str,
    arm_guard_enabled: bool,
    leg_guard_enabled: bool,
    local_tick: int,
    substep_in_tick: int,
    sim_tgt_arm_f32: np.ndarray,
    expected_arm_f32: np.ndarray,
    sim_tgt_leg_f32: np.ndarray,
    expected_leg_f32: np.ndarray,
    orig_leg_req_f32: np.ndarray,
    vel_tgt_all18_max_abs: float,
    eff_tgt_all18_max_abs: float,
    q_write_arm_f32: np.ndarray,
    qd_write_arm_f32: np.ndarray,
    q_pre_arm_f32: np.ndarray,
    qd_pre_arm_f32: np.ndarray,
    tau_applied_arm_f32: np.ndarray,
    q_write_leg_f32: np.ndarray,
    qd_write_leg_f32: np.ndarray,
    q_pre_leg_f32: np.ndarray,
    qd_pre_leg_f32: np.ndarray,
    tau_applied_leg_f32: np.ndarray,
    u64_arm: np.ndarray,
    arm_plan_a: float = 8.0,
    arm_hard_a: float = 8.5,
    leg_plan_a: float = 40.0,
    leg_hard_a: float = 42.0,
) -> None:
    """Fail-fast post-write verification called AFTER write_data_to_sim and BEFORE sim.step on BOTH channels!"""
    if not np.array_equal(sim_tgt_arm_f32, expected_arm_f32) or not np.array_equal(sim_tgt_leg_f32, expected_leg_f32):
        raise T06AbortError(
            {
                "code": "ERR_WRITE_TARGET_BUFFER_MISMATCH",
                "arm": arm_name,
                "local_tick": int(local_tick),
                "substep_in_tick": int(substep_in_tick),
                "max_arm_diff": float(np.max(np.abs(sim_tgt_arm_f32 - expected_arm_f32))),
                "max_leg_diff": float(np.max(np.abs(sim_tgt_leg_f32 - expected_leg_f32))),
            }
        )
    if (not leg_guard_enabled) and (not np.array_equal(sim_tgt_leg_f32, orig_leg_req_f32)):
        raise T06AbortError(
            {
                "code": "ERR_UNAUTHORIZED_LEG_MODIFICATION_ON_BASELINE",
                "arm": arm_name,
                "local_tick": int(local_tick),
                "substep_in_tick": int(substep_in_tick),
                "max_leg_diff": float(np.max(np.abs(sim_tgt_leg_f32 - orig_leg_req_f32))),
            }
        )
    if vel_tgt_all18_max_abs != 0.0 or eff_tgt_all18_max_abs != 0.0:
        raise T06AbortError(
            {
                "code": "ERR_NONZERO_VEL_OR_EFFORT_TARGET",
                "arm": arm_name,
                "local_tick": int(local_tick),
                "substep_in_tick": int(substep_in_tick),
                "vel_tgt_max_abs": float(vel_tgt_all18_max_abs),
                "eff_tgt_max_abs": float(eff_tgt_all18_max_abs),
            }
        )
    if not (
        np.isfinite(tau_applied_arm_f32).all() and np.isfinite(q_write_arm_f32).all() and np.isfinite(qd_write_arm_f32).all()
        and np.isfinite(tau_applied_leg_f32).all() and np.isfinite(q_write_leg_f32).all() and np.isfinite(qd_write_leg_f32).all()
    ):
        raise T06AbortError(
            {
                "code": "ERR_NONFINITE_POST_WRITE_STATE",
                "arm": arm_name,
                "local_tick": int(local_tick),
                "substep_in_tick": int(substep_in_tick),
            }
        )

    pd_arm_re = np.clip(
        ARM_KP_F64 * (sim_tgt_arm_f32.astype(np.float64) - q_write_arm_f32.astype(np.float64)) - ARM_KD_F64 * qd_write_arm_f32.astype(np.float64),
        -ARM_EFFORT_F64,
        ARM_EFFORT_F64,
    )
    pd_leg_re = np.clip(
        LEG_KP_F64 * (sim_tgt_leg_f32.astype(np.float64) - q_write_leg_f32.astype(np.float64)) - LEG_KD_F64 * qd_write_leg_f32.astype(np.float64),
        -LEG_EFFORT_F64,
        LEG_EFFORT_F64,
    )
    arm_pd_diff = float(np.max(np.abs(tau_applied_arm_f32.astype(np.float64) - pd_arm_re)))
    leg_pd_diff = float(np.max(np.abs(tau_applied_leg_f32.astype(np.float64) - pd_leg_re)))
    if (
        not np.array_equal(q_write_arm_f32, q_pre_arm_f32)
        or not np.array_equal(qd_write_arm_f32, qd_pre_arm_f32)
        or not np.array_equal(q_write_leg_f32, q_pre_leg_f32)
        or not np.array_equal(qd_write_leg_f32, qd_pre_leg_f32)
        or arm_pd_diff > 1e-4
        or leg_pd_diff > 1e-4
    ):
        raise T06AbortError(
            {
                "code": "ERR_WRITE_TORQUE_OR_STATE_PARITY",
                "arm": arm_name,
                "local_tick": int(local_tick),
                "substep_in_tick": int(substep_in_tick),
                "arm_pd_max_abs_diff": arm_pd_diff,
                "leg_pd_max_abs_diff": leg_pd_diff,
            }
        )

    if arm_guard_enabled:
        b_arm = compute_velocity_box_bound_a(tau_applied_arm_f32.astype(np.float64), u64_arm)
        _, abs_a, cons_a, _, _ = compute_arm_currents_three_ways(tau_applied_arm_f32.astype(np.float64), qd_write_arm_f32.astype(np.float64))
        if bool((b_arm > float(arm_plan_a)).any()) or bool((cons_a > float(arm_plan_a)).any()) or bool((abs_a > float(arm_hard_a)).any()):
            raise T06AbortError(
                {
                    "code": "ERR_POST_WRITE_ARM_POWER_BOUND_EXCEEDED",
                    "arm": arm_name,
                    "local_tick": int(local_tick),
                    "substep_in_tick": int(substep_in_tick),
                    "max_B_a": float(b_arm.max()),
                    "max_cons_a": float(cons_a.max()),
                    "max_abs_a": float(abs_a.max()),
                }
            )

    if leg_guard_enabled:
        _, abs_l, _, b_leg, _, _ = compute_leg_currents_three_ways(tau_applied_leg_f32.astype(np.float64), qd_write_leg_f32.astype(np.float64))
        if bool((b_leg > float(leg_plan_a)).any()) or bool((abs_l > float(leg_hard_a)).any()):
            raise T06AbortError(
                {
                    "code": "ERR_POST_WRITE_LEG_POWER_BOUND_EXCEEDED",
                    "arm": arm_name,
                    "local_tick": int(local_tick),
                    "substep_in_tick": int(substep_in_tick),
                    "max_leg_B_a": float(b_leg.max()),
                    "max_leg_abs_a": float(abs_l.max()),
                }
            )


def run_stub_substep_loop(
    *,
    num_substeps: int,
    arm_guard_enabled: bool,
    leg_guard_enabled: bool,
    q_req_arm_seq: list[np.ndarray],
    q_pre_arm_seq: list[np.ndarray],
    qd_pre_arm_seq: list[np.ndarray],
    q_min_arm_f32: np.ndarray,
    q_max_arm_f32: np.ndarray,
    q_req_leg_seq: list[np.ndarray],
    q_pre_leg_seq: list[np.ndarray],
    qd_pre_leg_seq: list[np.ndarray],
    q_min_leg_f32: np.ndarray,
    q_max_leg_f32: np.ndarray,
    orig_apply_action: Callable[[np.ndarray, np.ndarray], None],
    orig_write_data_to_sim: Callable[[], dict[str, Any]],
    orig_sim_step: Callable[[], None],
    orig_scene_update: Callable[[], None],
    arm_plan_a: float = 8.0,
    arm_hard_a: float = 8.5,
    leg_plan_a: float = 40.0,
    leg_hard_a: float = 42.0,
) -> int:
    completed = 0
    arm_name = "projected" if leg_guard_enabled else "baseline"
    for s in range(num_substeps):
        arm_out, leg_out = guard_pre_apply_dispatch(
            arm_name=arm_name,
            arm_guard_enabled=arm_guard_enabled,
            leg_guard_enabled=leg_guard_enabled,
            local_tick=1,
            substep_in_tick=s,
            q_req_arm_f32=q_req_arm_seq[s],
            q_pre_arm_f32=q_pre_arm_seq[s],
            qd_pre_arm_f32=qd_pre_arm_seq[s],
            q_min_arm_f32=q_min_arm_f32,
            q_max_arm_f32=q_max_arm_f32,
            arm_joint_names=arm_guard.JOINTS,
            q_req_leg_f32=q_req_leg_seq[s],
            q_pre_leg_f32=q_pre_leg_seq[s],
            qd_pre_leg_f32=qd_pre_leg_seq[s],
            q_min_leg_f32=q_min_leg_f32,
            q_max_leg_f32=q_max_leg_f32,
            leg_joint_names=LEG_JOINTS_12,
            arm_plan_a=arm_plan_a,
            arm_hard_a=arm_hard_a,
            leg_plan_a=leg_plan_a,
            leg_hard_a=leg_hard_a,
        )
        orig_apply_action(arm_out["q_send_f32"], leg_out["q_send_f32"])
        w_snap = orig_write_data_to_sim()
        guard_post_write_verify(
            arm_name=arm_name,
            arm_guard_enabled=arm_guard_enabled,
            leg_guard_enabled=leg_guard_enabled,
            local_tick=1,
            substep_in_tick=s,
            sim_tgt_arm_f32=w_snap["sim_tgt_arm_f32"],
            expected_arm_f32=arm_out["q_send_f32"],
            sim_tgt_leg_f32=w_snap["sim_tgt_leg_f32"],
            expected_leg_f32=leg_out["q_send_f32"],
            orig_leg_req_f32=q_req_leg_seq[s],
            vel_tgt_all18_max_abs=w_snap["vel_tgt_all18_max_abs"],
            eff_tgt_all18_max_abs=w_snap["eff_tgt_all18_max_abs"],
            q_write_arm_f32=w_snap["q_write_arm_f32"],
            qd_write_arm_f32=w_snap["qd_write_arm_f32"],
            q_pre_arm_f32=q_pre_arm_seq[s],
            qd_pre_arm_f32=qd_pre_arm_seq[s],
            tau_applied_arm_f32=w_snap["tau_applied_arm_f32"],
            q_write_leg_f32=w_snap["q_write_leg_f32"],
            qd_write_leg_f32=w_snap["qd_write_leg_f32"],
            q_pre_leg_f32=q_pre_leg_seq[s],
            qd_pre_leg_f32=qd_pre_leg_seq[s],
            tau_applied_leg_f32=w_snap["tau_applied_leg_f32"],
            u64_arm=arm_out["U"],
            arm_plan_a=arm_plan_a,
            arm_hard_a=arm_hard_a,
            leg_plan_a=leg_plan_a,
            leg_hard_a=leg_hard_a,
        )
        orig_sim_step()
        orig_scene_update()
        completed += 1
    return completed


def compute_act18_feedback(
    orig_act18: np.ndarray,
    orig_cmd_q18: np.ndarray,
    q_send_arm_f32: np.ndarray,
    default_q18: np.ndarray,
    *,
    arm_scale: float = ARM_ACTION_SCALE_RAD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arm-channel feedback ONLY (touches [: , 12:] on changed axes; legs [: , :12] strictly untouched)."""
    act = np.asarray(orig_act18, dtype=np.float32).copy()
    cmd = np.asarray(orig_cmd_q18, dtype=np.float32)
    q_send = np.asarray(q_send_arm_f32, dtype=np.float32)
    defq = np.asarray(default_q18, dtype=np.float32).reshape(18)

    if act.shape[-1] != 18 or cmd.shape != act.shape or q_send.shape != act[..., 12:].shape:
        raise ValueError("Shape mismatch in compute_act18_feedback")
    changed_mask = q_send != cmd[..., 12:]
    fb_arm = (q_send - defq[12:]) / np.float32(arm_scale)
    act[..., 12:] = np.where(changed_mask, fb_arm, act[..., 12:])
    diff_arm = act[..., 12:] - np.asarray(orig_act18, dtype=np.float32)[..., 12:]
    return act, changed_mask, diff_arm


def compute_act18_leg_feedback(
    cur_act18: np.ndarray,
    orig_cmd_q18: np.ndarray,
    q_send_leg_f32: np.ndarray,
    default_q18: np.ndarray,
    *,
    leg_scale: float = LEG_ACTION_SCALE_RAD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leg-channel feedback ONLY (touches [: , :12] on changed axes; arm [: , 12:] strictly untouched)."""
    act = np.asarray(cur_act18, dtype=np.float32).copy()
    cmd = np.asarray(orig_cmd_q18, dtype=np.float32)
    q_send = np.asarray(q_send_leg_f32, dtype=np.float32)
    defq = np.asarray(default_q18, dtype=np.float32).reshape(18)

    if act.shape[-1] != 18 or cmd.shape != act.shape or q_send.shape != act[..., :12].shape:
        raise ValueError("Shape mismatch in compute_act18_leg_feedback")
    changed_mask = q_send != cmd[..., :12]
    fb_leg = (q_send - defq[:12]) / np.float32(leg_scale)
    act[..., :12] = np.where(changed_mask, fb_leg, act[..., :12])
    diff_leg = act[..., :12] - np.asarray(cur_act18, dtype=np.float32)[..., :12]
    return act, changed_mask, diff_leg


# ---------------------------------------------------------------------------
# Episode-Cut Summaries (Arm 8.5 A + Leg 42.0 A + BMS 225 Nm > 30 ms)
# ---------------------------------------------------------------------------

def episode_segments_1d(ep_ids: np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(ep_ids)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Expected non-empty 1D episode_ids")
    cuts = np.r_[0, np.flatnonzero(arr[1:] != arr[:-1]) + 1, arr.size]
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:])]


def compute_episode_cut_windows_1d(
    values: np.ndarray,
    ep_ids: np.ndarray,
    *,
    threshold: float,
    dt_ms: float,
    window_ms_list: tuple[int, ...] = (1, 10, 30, 100),
    strict_gt: bool = True,
) -> dict[str, Any]:
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1 or y.shape != np.shape(ep_ids) or not np.isfinite(y).all():
        raise ValueError("Unaligned or non-finite 1D series")
    peaks: dict[str, float | None] = {str(w): None for w in window_ms_list}
    longest_steps = 0
    total_exceed_steps = 0
    for a, b in episode_segments_1d(ep_ids):
        seg = y[a:b]
        cond = (seg > threshold) if strict_gt else (seg >= threshold)
        total_exceed_steps += int(cond.sum())
        edges = np.flatnonzero(np.diff(np.r_[0, cond.astype(np.int8), 0]))
        longest_steps = max(longest_steps, int(np.max(edges[1::2] - edges[::2], initial=0)))
        for w_ms in window_ms_list:
            n_win = int(round(float(w_ms) / float(dt_ms)))
            if n_win >= 1 and abs(n_win * float(dt_ms) - float(w_ms)) < 1e-6 and n_win <= seg.size:
                val = float(seg.max()) if n_win == 1 else float(np.lib.stride_tricks.sliding_window_view(seg, n_win).mean(axis=-1).max())
                key = str(w_ms)
                peaks[key] = val if peaks[key] is None else max(val, peaks[key])
    return {
        "window_mean_peak": peaks,
        "total_exceed_steps": total_exceed_steps,
        "total_exceed_ms": float(total_exceed_steps * dt_ms),
        "longest_exceed_steps": longest_steps,
        "longest_exceed_ms": float(longest_steps * dt_ms),
    }


def compute_pre_hit_mask_2d(
    hit_mask_2d: np.ndarray,
    ep_ids_2d: np.ndarray,
    *,
    dt_ms: float,
    pre_window_ms: float = 30.0,
) -> np.ndarray:
    hm = np.asarray(hit_mask_2d, dtype=bool)
    ep = np.asarray(ep_ids_2d)
    if hm.ndim != 2 or hm.shape != ep.shape:
        raise ValueError("Expected matched 2D (T, N) hit_mask and episode_ids")
    n_steps = int(round(pre_window_ms / dt_ms))
    pre = np.zeros_like(hm, dtype=bool)
    for k in range(1, n_steps + 1):
        if k < hm.shape[0]:
            pre[:-k] |= hm[k:] & (ep[k:] == ep[:-k])
    return pre


def _basic_dist_stats(y: np.ndarray, dt_ms: float, *, hard_a: float = 8.5, plan_a: float = 8.0) -> dict[str, Any]:
    if y.size == 0:
        return {"samples": 0}
    p95, p99 = np.percentile(y, [95, 99])
    hk = "gt8p5" if abs(hard_a - 8.5) < 1e-9 else "gt42"
    pk = "gt8p0" if abs(plan_a - 8.0) < 1e-9 else "gt40"
    nk = "lt_neg8p5" if abs(hard_a - 8.5) < 1e-9 else "lt_neg42"
    return {
        "samples": int(y.size),
        "min_a": float(y.min()),
        "peak_a": float(y.max()),
        "rms_a": float(np.sqrt(np.mean(y ** 2))),
        "p95_a": float(p95),
        "p99_a": float(p99),
        f"{hk}_samples": int((y > hard_a).sum()),
        f"{hk}_ms": float((y > hard_a).sum() * dt_ms),
        f"{pk}_samples": int((y > plan_a).sum()),
        f"{nk}_samples": int((y < -hard_a).sum()),
        f"{nk}_ms": float((y < -hard_a).sum() * dt_ms),
    }


def _summarize_channel_series_2d(
    tau_tnk: np.ndarray,
    qd_tnk: np.ndarray,
    ep_ids_tn: np.ndarray,
    phase_code_tn: np.ndarray,
    hit_mask_tn: np.ndarray,
    *,
    dt_ms: float,
    local_tick_t: np.ndarray,
    substep_in_tick_t: np.ndarray | None,
    channel: str,
) -> dict[str, Any]:
    if channel == "arm":
        signed, absolute, conservative, loss_w, mech_w = compute_arm_currents_three_ways(tau_tnk, qd_tnk)
        vbus, hard_a, plan_a, eff_lim, spd_lim = ARM_VBUS_F64, 8.5, 8.0, ARM_EFFORT_F64, ARM_SPEED_F64
        hk = "gt8p5"
    else:
        signed, absolute, conservative, _b, loss_w, mech_w = compute_leg_currents_three_ways(tau_tnk, qd_tnk)
        vbus, hard_a, plan_a, eff_lim, spd_lim = LEG_BUS_VOLTAGE_V, LEG_HARD_A, LEG_PLAN_A, LEG_EFFORT_F64, LEG_SPEED_F64
        hk = "gt42"

    _, n_env = signed.shape
    series_map = {"signed": signed, "absolute": absolute, "conservative": conservative}
    win_list = (1, 10, 30, 100) if dt_ms <= 1.0 + 1e-9 else (10, 30, 100)

    total_out: dict[str, Any] = {}
    for name, arr in series_map.items():
        base_s = _basic_dist_stats(arr.reshape(-1), dt_ms, hard_a=hard_a, plan_a=plan_a)
        merged_peaks: dict[str, float | None] = {str(w): None for w in (1, 10, 30, 100)}
        longest_ms = 0.0
        envs_gt = 0
        per_env_gt_ms: list[float] = []
        per_env_longest_ms: list[float] = []
        for e in range(n_env):
            w_info = compute_episode_cut_windows_1d(
                arr[:, e], ep_ids_tn[:, e], threshold=hard_a, dt_ms=dt_ms, window_ms_list=win_list, strict_gt=True
            )
            per_env_gt_ms.append(w_info["total_exceed_ms"])
            per_env_longest_ms.append(w_info["longest_exceed_ms"])
            if w_info["total_exceed_steps"] > 0:
                envs_gt += 1
            longest_ms = max(longest_ms, w_info["longest_exceed_ms"])
            for wk, wv in w_info["window_mean_peak"].items():
                if wv is not None:
                    merged_peaks[wk] = wv if merged_peaks[wk] is None else max(merged_peaks[wk], wv)
        gt_idx = np.argwhere(arr > hard_a)
        first_ex = None
        if gt_idx.size > 0:
            ti, ei = int(gt_idx[0, 0]), int(gt_idx[0, 1])
            first_ex = {
                "step_index": ti,
                "local_tick": int(local_tick_t[ti]),
                "substep_in_tick": int(substep_in_tick_t[ti]) if substep_in_tick_t is not None else None,
                "env_id": ei,
                "episode_id": int(ep_ids_tn[ti, ei]),
                "phase": PHASE_NAMES[int(phase_code_tn[ti, ei])],
                "value_a": float(arr[ti, ei]),
            }
        flat_max = int(np.argmax(arr))
        wt, we = divmod(flat_max, n_env)
        worst_ex = {
            "step_index": int(wt),
            "local_tick": int(local_tick_t[wt]),
            "substep_in_tick": int(substep_in_tick_t[wt]) if substep_in_tick_t is not None else None,
            "env_id": int(we),
            "episode_id": int(ep_ids_tn[wt, we]),
            "phase": PHASE_NAMES[int(phase_code_tn[wt, we])],
            "value_a": float(arr[wt, we]),
            "tau": tau_tnk[wt, we].astype(float).tolist(),
            "qd": qd_tnk[wt, we].astype(float).tolist(),
            "axis_loss_w": loss_w[wt, we].tolist(),
            "axis_mech_w": mech_w[wt, we].tolist(),
        }
        total_out[name] = {
            **base_s,
            f"envs_{hk}": envs_gt,
            "window_mean_peak_a": merged_peaks,
            f"longest_{hk}_ms": longest_ms,
            f"per_env_{hk}_ms": per_env_gt_ms,
            f"per_env_longest_{hk}_ms": per_env_longest_ms,
            f"first_{hk}": first_ex,
            "worst_sample": worst_ex,
        }

    pos_w = np.maximum(mech_w, 0.0)
    axis_summary: dict[str, Any] = {
        "mean_loss_w": loss_w.mean(axis=(0, 1)).tolist(),
        "mean_mech_signed_w": mech_w.mean(axis=(0, 1)).tolist(),
        "mean_mech_pos_w": pos_w.mean(axis=(0, 1)).tolist(),
        "mean_signed_axis_a": ((loss_w + mech_w) / vbus).mean(axis=(0, 1)).tolist(),
        "mean_conservative_axis_a": ((loss_w + pos_w) / vbus).mean(axis=(0, 1)).tolist(),
        "peak_conservative_axis_a": ((loss_w + pos_w) / vbus).max(axis=(0, 1)).tolist(),
        "velocity_over_nominal_samples": (np.abs(qd_tnk) > spd_lim).sum(axis=(0, 1)).tolist(),
        "effort_saturated_samples": (np.abs(tau_tnk) >= eff_lim - 1e-4).sum(axis=(0, 1)).tolist(),
    }
    if channel == "arm":
        axis_summary["velocity_over_6rads_ref_samples"] = (np.abs(qd_tnk) > REF_ARM_SPEED_RAD_S).sum(axis=(0, 1)).tolist()

    by_phase = {pname: {k: _basic_dist_stats(v[phase_code_tn == code], dt_ms, hard_a=hard_a, plan_a=plan_a) for k, v in series_map.items()} for code, pname in enumerate(PHASE_NAMES)}
    pre30_mask = compute_pre_hit_mask_2d(hit_mask_tn, ep_ids_tn, dt_ms=dt_ms, pre_window_ms=30.0)
    return {
        "dt_ms": float(dt_ms),
        "total": total_out,
        "axis_summary": axis_summary,
        "by_phase": by_phase,
        "pre30": {k: _basic_dist_stats(v[pre30_mask], dt_ms, hard_a=hard_a, plan_a=plan_a) for k, v in series_map.items()},
        "outside_pre30": {k: _basic_dist_stats(v[~pre30_mask], dt_ms, hard_a=hard_a, plan_a=plan_a) for k, v in series_map.items()},
    }


def summarize_arm_series_2d(
    tau_tn6: np.ndarray,
    qd_tn6: np.ndarray,
    ep_ids_tn: np.ndarray,
    phase_code_tn: np.ndarray,
    hit_mask_tn: np.ndarray,
    *,
    dt_ms: float,
    local_tick_t: np.ndarray,
    substep_in_tick_t: np.ndarray | None = None,
) -> dict[str, Any]:
    return _summarize_channel_series_2d(
        tau_tn6, qd_tn6, ep_ids_tn, phase_code_tn, hit_mask_tn,
        dt_ms=dt_ms, local_tick_t=local_tick_t, substep_in_tick_t=substep_in_tick_t, channel="arm",
    )


def summarize_leg_series_2d(
    tau_tn12: np.ndarray,
    qd_tn12: np.ndarray,
    ep_ids_tn: np.ndarray,
    phase_code_tn: np.ndarray,
    hit_mask_tn: np.ndarray,
    *,
    dt_ms: float,
    local_tick_t: np.ndarray,
    substep_in_tick_t: np.ndarray | None = None,
) -> dict[str, Any]:
    return _summarize_channel_series_2d(
        tau_tn12, qd_tn12, ep_ids_tn, phase_code_tn, hit_mask_tn,
        dt_ms=dt_ms, local_tick_t=local_tick_t, substep_in_tick_t=substep_in_tick_t, channel="leg",
    )


def summarize_envelope_coverage(
    qd_post_tn6: np.ndarray,
    u_tn6: np.ndarray,
    b_req_tn: np.ndarray,
    b_send_f32_tn: np.ndarray,
    b_send_f64_tn: np.ndarray,
    ep_ids_tn: np.ndarray,
    local_tick_t: np.ndarray,
    substep_in_tick_t: np.ndarray,
    *,
    arm_guard_enabled: bool,
) -> dict[str, Any]:
    abs_post = np.abs(np.asarray(qd_post_tn6, dtype=np.float64))
    u = np.asarray(u_tn6, dtype=np.float64)
    margin = abs_post - u
    exc_axis = abs_post > u
    exc_any = exc_axis.any(axis=-1)
    n_exc = int(exc_any.sum())

    worst_exc = None
    if n_exc > 0:
        flat_i = int(np.argmax(margin.max(axis=-1)))
        wt, we = divmod(flat_i, abs_post.shape[1])
        worst_exc = {
            "step_index": int(wt),
            "local_tick": int(local_tick_t[wt]),
            "substep_in_tick": int(substep_in_tick_t[wt]),
            "env_id": int(we),
            "episode_id": int(ep_ids_tn[wt, we]),
            "qd_post_6": qd_post_tn6[wt, we].astype(float).tolist(),
            "U_6": u[wt, we].tolist(),
            "excess_rad_s": margin[wt, we].tolist(),
        }

    return {
        "arm_guard_enabled": bool(arm_guard_enabled),
        "note": "Active v2 velocity-box arm guard; B(tau) is a triangle-inequality upper bound (NOT realized current).",
        "vbox_rad_s": VBOX_RAD_S.tolist(),
        "total_env_substeps": int(exc_any.size),
        "envelope_exceeded_substeps": n_exc,
        "envelope_exceeded_per_axis": exc_axis.sum(axis=(0, 1)).tolist(),
        "max_abs_qd_post_per_axis": abs_post.max(axis=(0, 1)).tolist(),
        "max_U_per_axis": u.max(axis=(0, 1)).tolist(),
        "max_abs_qd_post_minus_U_per_axis": margin.max(axis=(0, 1)).tolist(),
        "B_req_peak_a": float(np.max(b_req_tn)),
        "B_send_f32_peak_a": float(np.max(b_send_f32_tn)),
        "B_send_f64_peak_a": float(np.max(b_send_f64_tn)),
        "worst_envelope_exceeded": worst_exc,
    }


def summarize_leg_bms_1khz(
    sum12_tau_tn: np.ndarray,
    leg_signed_a_tn: np.ndarray,
    leg_cons_a_tn: np.ndarray,
    ep_ids_tn: np.ndarray,
    *,
    dt_ms: float = 1.0,
) -> dict[str, Any]:
    s12 = np.asarray(sum12_tau_tn, dtype=np.float64)
    lsig = np.asarray(leg_signed_a_tn, dtype=np.float64)
    lcons = np.asarray(leg_cons_a_tn, dtype=np.float64)
    ep = np.asarray(ep_ids_tn)
    if s12.ndim != 2 or s12.shape != ep.shape or lsig.shape != s12.shape or lcons.shape != s12.shape:
        raise ValueError("Shape mismatch in summarize_leg_bms_1khz")

    n_env = s12.shape[1]
    max_bms_run_ms = 0.0
    envs_bms_viol = 0
    per_env_bms_longest_ms: list[float] = []
    per_env_bms_gt225_ms: list[float] = []
    bms_viol_env_ids: list[int] = []
    max_allowed_steps = int(round(BMS_MAX_BURST_MS / dt_ms))
    for e in range(n_env):
        info = compute_episode_cut_windows_1d(
            s12[:, e], ep[:, e], threshold=BMS_SUM12_LIMIT_NM, dt_ms=dt_ms, window_ms_list=(1, 10, 30), strict_gt=True
        )
        per_env_bms_longest_ms.append(info["longest_exceed_ms"])
        per_env_bms_gt225_ms.append(info["total_exceed_ms"])
        max_bms_run_ms = max(max_bms_run_ms, info["longest_exceed_ms"])
        if info["longest_exceed_steps"] > max_allowed_steps:
            envs_bms_viol += 1
            bms_viol_env_ids.append(e)

    labs = np.abs(lsig)
    return {
        "dt_ms": float(dt_ms),
        "bms_sum12_limit_nm": BMS_SUM12_LIMIT_NM,
        "bms_strict_gt_ms_threshold": BMS_MAX_BURST_MS,
        "sum12_tau_peak_nm": float(s12.max()),
        "max_per_episode_bms_gt225_ms": max_bms_run_ms,
        "envs_bms_strictly_gt_30ms": envs_bms_viol,
        "bms_viol_env_ids": bms_viol_env_ids,
        "per_env_bms_longest_gt225_ms": per_env_bms_longest_ms,
        "per_env_bms_total_gt225_ms": per_env_bms_gt225_ms,
        "leg_bus_voltage_v": LEG_BUS_VOLTAGE_V,
        "leg_current_limit_a": LEG_HARD_A,
        "leg_current_abs_peak_a": float(labs.max()),
        "leg_current_cons_peak_a": float(lcons.max()),
        "leg_current_abs_gt42a_ms": float((labs > LEG_HARD_A).sum() * dt_ms),
        "leg_current_cons_gt42a_ms": float((lcons > LEG_HARD_A).sum() * dt_ms),
        "envs_leg_abs_gt42a": int((labs > LEG_HARD_A).any(axis=0).sum()),
        "envs_leg_cons_gt42a": int((lcons > LEG_HARD_A).any(axis=0).sum()),
        "separation_note": "BMS (>225 Nm strictly >30 ms) and 28V/42A leg current model are independent risks; passing one does NOT mask failing the other.",
    }


def verify_initial_pair_alignment(
    base_init: dict[str, Any],
    proj_init: dict[str, Any],
    *,
    tol: float = 1e-5,
) -> dict[str, Any]:
    discrete_keys = ("num_envs", "traj_ids", "target_active", "target_zone_id", "post_jump_types", "init_plan_sha256")
    for k in discrete_keys:
        if base_init.get(k) != proj_init.get(k):
            raise RuntimeError(f"Initial pair discrete mismatch on {k}")

    float_keys = ("root_state_w", "q18", "qd18", "first_obs", "first_action", "target_pos", "target_times_s")
    max_diffs: dict[str, float] = {}
    for k in float_keys:
        a = np.asarray(base_init[k], dtype=np.float64)
        b = np.asarray(proj_init[k], dtype=np.float64)
        if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise RuntimeError(f"Initial pair shape or non-finite error on {k}")
        d = float(np.max(np.abs(a - b))) if a.size > 0 else 0.0
        max_diffs[k] = d
        if d > float(tol):
            raise RuntimeError(f"Initial pair float diff exceeded tol={tol} on {k}: max_abs_diff={d}")
    return {
        "aligned": True,
        "tolerance": float(tol),
        "discrete_exact_match": True,
        "float_max_abs_diff": max_diffs,
        "overall_max_abs_diff": max(max_diffs.values()) if max_diffs else 0.0,
    }


def build_pair_comparison(
    num_envs: int,
    num_slots: int,
    base_shots: dict[tuple[str, int, int, int], dict[str, Any]],
    proj_shots: dict[tuple[str, int, int, int], dict[str, Any]],
    base_first_term: dict[int, int | None],
    proj_first_term: dict[int, int | None],
    proj_ep0_leg_limited_by_env_slot: dict[tuple[int, int], int],
    *,
    proj_ep0_arm_limited_by_env_slot: dict[tuple[int, int], int] | None = None,
    base_first_cause_by_env: dict[int, str] | None = None,
    proj_first_cause_by_env: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compare strictly paired initial-episode (episode_id == 0) slots using corrected analytical keys."""
    per_env: list[dict[str, Any]] = []
    common_triggered = 0
    both_legal = 0
    base_only_legal = 0
    proj_only_legal = 0
    both_illegal = 0
    base_only_triggered = 0
    proj_only_triggered = 0
    neither_triggered = 0
    newly_terminated_env_ids: list[int] = []
    recovered_env_ids: list[int] = []
    earlier_term_env_ids: list[int] = []
    base_only_loss_categories = Counter()
    proj_only_gain_base_categories = Counter()
    common_base_pos_err: list[float] = []
    common_proj_pos_err: list[float] = []
    common_base_ori_err: list[float] = []
    common_proj_ori_err: list[float] = []
    common_base_net_clr: list[float] = []
    common_proj_net_clr: list[float] = []

    def _anal_fields(shot_rec: dict[str, Any] | None) -> tuple[str | None, float | None, float | None, float | None]:
        if not shot_rec or not isinstance(shot_rec.get("analytical"), dict):
            return None, None, None, None
        an = shot_rec["analytical"]
        cat = an.get("fault_category")
        if cat is None:
            cat = "legal" if an.get("legal_return") else "unknown"
        pos_e = an.get("pos_err_m")
        ori_e = an.get("ori_err_deg")
        clr = an.get("net_clearance_m")
        return (
            str(cat),
            float(pos_e) if pos_e is not None else None,
            float(ori_e) if ori_e is not None else None,
            float(clr) if clr is not None else None,
        )

    for e in range(num_envs):
        bt = base_first_term.get(e)
        pt = proj_first_term.get(e)
        if bt is None and pt is not None:
            newly_terminated_env_ids.append(e)
        elif bt is not None and pt is None:
            recovered_env_ids.append(e)
        elif bt is not None and pt is not None and pt < bt:
            earlier_term_env_ids.append(e)

        slot_rows: list[dict[str, Any]] = []
        for s in range(num_slots):
            bs = base_shots.get(("S3", e, 0, s))
            ps = proj_shots.get(("S3", e, 0, s))
            if bs is None and ps is None:
                continue
            b_trig = bool(bs and bs["status"].startswith("triggered_"))
            p_trig = bool(ps and ps["status"].startswith("triggered_"))
            b_leg = bool(bs and bs["historical_valid"] and isinstance(bs.get("analytical"), dict) and bs["analytical"].get("legal_return"))
            p_leg = bool(ps and ps["historical_valid"] and isinstance(ps.get("analytical"), dict) and ps["analytical"].get("legal_return"))
            b_cat, b_pos, b_ori, b_clr = _anal_fields(bs)
            p_cat, p_pos, p_ori, p_clr = _anal_fields(ps)

            if b_trig and p_trig:
                common_triggered += 1
                if b_pos is not None:
                    common_base_pos_err.append(b_pos)
                if p_pos is not None:
                    common_proj_pos_err.append(p_pos)
                if b_ori is not None:
                    common_base_ori_err.append(b_ori)
                if p_ori is not None:
                    common_proj_ori_err.append(p_ori)
                if b_clr is not None:
                    common_base_net_clr.append(b_clr)
                if p_clr is not None:
                    common_proj_net_clr.append(p_clr)
                if b_leg and p_leg:
                    both_legal += 1
                    outcome = "both_legal"
                elif b_leg and not p_leg:
                    base_only_legal += 1
                    outcome = "base_only_legal"
                    base_only_loss_categories[str(p_cat)] += 1
                elif not b_leg and p_leg:
                    proj_only_legal += 1
                    outcome = "proj_only_legal"
                    proj_only_gain_base_categories[str(b_cat)] += 1
                else:
                    both_illegal += 1
                    outcome = "both_illegal"
            elif b_trig and not p_trig:
                base_only_triggered += 1
                outcome = "base_only_triggered"
            elif not b_trig and p_trig:
                proj_only_triggered += 1
                outcome = "proj_only_triggered"
            else:
                neither_triggered += 1
                outcome = "neither_triggered"

            slot_rows.append(
                {
                    "slot_idx": s,
                    "baseline_status": bs["status"] if bs else None,
                    "projected_status": ps["status"] if ps else None,
                    "baseline_legal": b_leg,
                    "projected_legal": p_leg,
                    "baseline_fault_category": b_cat,
                    "projected_fault_category": p_cat,
                    "baseline_pos_err_m": b_pos,
                    "projected_pos_err_m": p_pos,
                    "baseline_ori_err_deg": b_ori,
                    "projected_ori_err_deg": p_ori,
                    "baseline_net_clearance_m": b_clr,
                    "projected_net_clearance_m": p_clr,
                    "projected_leg_guard_active_substeps": int(proj_ep0_leg_limited_by_env_slot.get((e, s), 0)),
                    "projected_arm_guard_active_substeps": int((proj_ep0_arm_limited_by_env_slot or {}).get((e, s), 0)),
                    "paired_outcome": outcome,
                }
            )
        per_env.append(
            {
                "env_id": e,
                "baseline_first_term_tick": bt,
                "projected_first_term_tick": pt,
                "baseline_first_cause": (base_first_cause_by_env or {}).get(e),
                "projected_first_cause": (proj_first_cause_by_env or {}).get(e),
                "initial_episode_slots": slot_rows,
            }
        )

    return {
        "scope_note": "Strictly paired on initial episode (episode_id == 0) only; post-reset episodes diverge in RNG and are reported separately.",
        "initial_episode_paired_counts": {
            "common_triggered_slots": common_triggered,
            "both_legal": both_legal,
            "base_only_legal": base_only_legal,
            "proj_only_legal": proj_only_legal,
            "both_illegal": both_illegal,
            "base_only_triggered": base_only_triggered,
            "proj_only_triggered": proj_only_triggered,
            "neither_triggered": neither_triggered,
            "net_legal_gain_on_common": proj_only_legal - base_only_legal,
            "base_only_legal_projected_fault_categories": dict(base_only_loss_categories),
            "proj_only_legal_baseline_fault_categories": dict(proj_only_gain_base_categories),
            "common_mean_pos_err_m": {
                "baseline": float(np.mean(common_base_pos_err)) if common_base_pos_err else None,
                "projected": float(np.mean(common_proj_pos_err)) if common_proj_pos_err else None,
                "baseline_n": len(common_base_pos_err),
                "projected_n": len(common_proj_pos_err),
            },
            "common_mean_ori_err_deg": {
                "baseline": float(np.mean(common_base_ori_err)) if common_base_ori_err else None,
                "projected": float(np.mean(common_proj_ori_err)) if common_proj_ori_err else None,
                "baseline_n": len(common_base_ori_err),
                "projected_n": len(common_proj_ori_err),
            },
            "common_mean_net_clearance_m": {
                "baseline": float(np.mean(common_base_net_clr)) if common_base_net_clr else None,
                "projected": float(np.mean(common_proj_net_clr)) if common_proj_net_clr else None,
                "baseline_valid_n": len(common_base_net_clr),
                "projected_valid_n": len(common_proj_net_clr),
            },
        },
        "termination_shift": {
            "newly_terminated_env_ids": newly_terminated_env_ids,
            "recovered_env_ids": recovered_env_ids,
            "earlier_term_env_ids": earlier_term_env_ids,
        },
        "per_env": per_env,
    }


# ---------------------------------------------------------------------------
# Strict CLI & Offline Evidence Binding (T06-v3 paired-audit + leg paired-ray)
# ---------------------------------------------------------------------------

def _reject_duplicate_cli_flags(argv: list[str]) -> None:
    seen: set[str] = set()
    for tok in argv:
        if tok.startswith("--"):
            flag = tok.split("=", 1)[0]
            if flag in seen:
                raise ValueError(f"Duplicate CLI flag rejected: {flag}")
            seen.add(flag)


def parse_strict_t06_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    _reject_duplicate_cli_flags(raw)

    p = argparse.ArgumentParser(
        description="T06-v3 1 kHz per-substep fixed-arm + leg paired-ray paired-audit (no training mode)",
        allow_abbrev=False,
    )
    p.add_argument("--job", required=True)
    p.add_argument("--mode", required=True, choices=("paired-audit",))
    p.add_argument("--guard", required=True, choices=("velocity-box",))
    p.add_argument("--leg-guard", required=True, choices=("paired-ray",))
    p.add_argument("--leg-plan-a", required=True, type=float)
    p.add_argument("--leg-hard-a", required=True, type=float)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--receipt", required=True, type=Path)
    p.add_argument("--prior-receipt", required=True, type=Path)
    p.add_argument("--v2-receipt", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--power-report", required=True, type=Path)
    p.add_argument("--projection-report", required=True, type=Path)
    p.add_argument("--cpu-report", required=True, type=Path)
    p.add_argument("--parity-vectors", required=True, type=Path)
    p.add_argument("--leg-report", required=True, type=Path)
    p.add_argument("--leg-vectors", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--resolved-config", required=True, type=Path)
    p.add_argument("--backend", required=True, choices=("isaaclab",))
    p.add_argument("--headless", action="store_true", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--actor", required=True, choices=("live",))
    p.add_argument("--num-envs", required=True, type=int)
    p.add_argument("--suite", required=True)
    p.add_argument("--ticks", required=True, type=int)
    p.add_argument("--base-seed", required=True, type=int)
    p.add_argument("--pair-seed", required=True, type=int)
    p.add_argument("--post-jump-reset-prob", required=True, type=float)
    p.add_argument("--physics-dt", required=True, type=float)
    p.add_argument("--control-dt", required=True, type=float)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--plan-a", required=True, type=float)
    p.add_argument("--hard-a", required=True, type=float)
    args = p.parse_args(raw)

    expected_out = E_ROOT / "runs" / "next_l41" / "T06" / JOB_ID_EXPECTED
    checks = [
        (args.job == JOB_ID_EXPECTED, f"job must be {JOB_ID_EXPECTED}"),
        (args.mode == "paired-audit", "mode must be paired-audit"),
        (args.guard == "velocity-box", "guard must be velocity-box"),
        (args.leg_guard == "paired-ray", "leg-guard must be paired-ray"),
        (abs(args.leg_plan_a - 40.0) < 1e-12, "leg-plan-a must be 40.0"),
        (abs(args.leg_hard_a - 42.0) < 1e-12, "leg-hard-a must be 42.0"),
        (args.output_dir == expected_out, f"output-dir must be {expected_out}"),
        (args.device == "cuda:0", "device must be cuda:0"),
        (args.num_envs == 8, "num-envs must be 8"),
        (args.suite == "S3", "suite must be S3"),
        (args.ticks == 1310, "ticks must be 1310"),
        (args.base_seed == 202699, "base-seed must be 202699"),
        (args.pair_seed == 203008, "pair-seed must be 203008 (new seed for T06-v3; 203006/203007 forbidden)"),
        (abs(args.post_jump_reset_prob - 0.25) < 1e-12, "post-jump-reset-prob must be 0.25"),
        (abs(args.physics_dt - 0.001) < 1e-12, "physics-dt must be 0.001"),
        (abs(args.control_dt - 0.01) < 1e-12, "control-dt must be 0.01"),
        (list(args.arms) == ["baseline", "projected"], "arms must be exact ['baseline', 'projected']"),
        (abs(args.plan_a - 8.0) < 1e-12, "plan-a must be 8.0"),
        (abs(args.hard_a - 8.5) < 1e-12, "hard-a must be 8.5"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"Rejected non-approved T06-v3 CLI argument: {msg}")
    return args


def parse_source_sha256_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed source.sha256 line: {line}")
        out[parts[1].strip()] = parts[0].strip()
    return out


def validate_offline_evidence(report: dict[str, Any], out_dir: Path, expected_source_hashes: dict[str, str]) -> None:
    cases = report.get("cases")
    if not (
        out_dir == E_ROOT / "runs" / "next_l41" / "T06" / JOB_ID_EXPECTED
        and report.get("schema") == OFFLINE_SCHEMA_EXPECTED
        and report.get("job_id") == JOB_ID_EXPECTED
        and report.get("run_dir") == str(out_dir)
        and report.get("all_passed") is True
        and report.get("total_count") == report.get("passed_count") == OFFLINE_CASE_COUNT
        and isinstance(cases, list)
        and len(cases) == OFFLINE_CASE_COUNT
        and all(
            isinstance(c, dict) and c.get("passed") is True and str(c.get("name")).startswith(f"{i:02d}_")
            for i, c in enumerate(cases, start=1)
        )
        and isinstance(report.get("source_sha256"), dict)
        and report.get("source_sha256") == expected_source_hashes
    ):
        raise RuntimeError("Offline tests missing, stale, incomplete, hash-mismatched, or failed for " + JOB_ID_EXPECTED)


def _write_exclusive_text(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {path}")
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# Live Isaac Lab 1 kHz Paired Audit Execution (baseline -> projected)
# ---------------------------------------------------------------------------

def run_paired_audit(args: argparse.Namespace) -> int:
    t_wall_start = time.perf_counter()
    ta.install_forbidden_path_audit_hook()

    # 1) Verify all 85 locked inputs BEFORE touching Isaac or models!
    inputs_before = verify_all_locked_t06_inputs(E_ROOT)
    locked = get_locked_t06_inputs(E_ROOT)

    for cli_p, key in (
        (args.receipt, "t02_v3_done"),
        (args.prior_receipt, "t06_v1_done"),
        (args.v2_receipt, "t06_v2_done"),
        (args.manifest, "t01_manifest"),
        (args.power_report, "t05_power_audit_json"),
        (args.projection_report, "t06_cpu_projection_json"),
        (args.cpu_report, "t06_v2_cpu_counterfactual"),
        (args.parity_vectors, "t06_v2_cpu_parity_npz"),
        (args.leg_report, "t06_v3_cpu_leg_precheck"),
        (args.leg_vectors, "t06_v3_cpu_leg_vectors"),
        (args.checkpoint, "live_pt"),
        (args.resolved_config, "resolved_config"),
    ):
        if Path(cli_p) != locked[key][0]:
            raise ValueError(f"CLI path for {key} ({cli_p}) != locked path ({locked[key][0]})")

    # Verify T01, T02-v3, T06-v1, T06-v2 receipts and T01 manifest digest
    t01_receipt = json.loads(locked["t01_done"][0].read_text(encoding="utf-8"))
    if t01_receipt.get("status") != "DONE" or t01_receipt.get("exit_code") != 0:
        raise RuntimeError("T01 receipt not DONE/0")

    for r_path, res_path, lbl in (
        (args.receipt, locked["t02_v3_result"][0], "T02-v3"),
        (args.prior_receipt, locked["t06_v1_result"][0], "T06-v1"),
        (args.v2_receipt, locked["t06_v2_result"][0], "T06-v2"),
    ):
        rec = json.loads(r_path.read_text(encoding="utf-8"))
        res_j = json.loads(res_path.read_text(encoding="utf-8"))
        if (
            rec.get("status") != "DONE"
            or rec.get("exit_code") != 0
            or rec.get("last_json") != res_j
            or rec.get("metrics", {}).get("process_stopped") is not True
            or rec.get("metrics", {}).get("safety_conflict") is not False
        ):
            raise RuntimeError(f"{lbl} receipt parity verification failed")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_no_hash = dict(manifest)
    declared_msha = manifest_no_hash.pop("manifest_sha256", None)
    recomputed_msha = hashlib.sha256(
        json.dumps(manifest_no_hash, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if declared_msha != recomputed_msha or recomputed_msha != MANIFEST_SHA256_EXPECTED:
        raise RuntimeError(f"T01 manifest SHA mismatch: {declared_msha} vs {recomputed_msha}")

    from eth_normal_hit.next_l41 import contract

    t01_6 = contract.verify_all_t01_inputs(E_ROOT)
    if not all(v["hash_verified"] for v in t01_6.values()):
        raise RuntimeError("contract.verify_all_t01_inputs failed")

    # Sanity-check H/X reports & allow_pickle=False NPZ files
    with np.load(args.parity_vectors, allow_pickle=False) as _pz:
        if not np.array_equal(np.asarray(_pz["vbox"], dtype=np.float64), VBOX_RAD_S):
            raise RuntimeError("parity_vectors.npz vbox mismatch")
    with np.load(args.leg_vectors, allow_pickle=False) as _lz:
        if tuple(_lz["leg_joint_names"]) != LEG_JOINTS_12:
            raise RuntimeError("leg_vectors.npz joint_names mismatch")

    out_dir = Path(args.output_dir)
    check_lexical_path_safe(out_dir)
    if not out_dir.is_dir():
        raise RuntimeError(f"Output directory does not exist: {out_dir}")
    src_sha_path = out_dir / "source.sha256"
    verify_regular_single_link_sha256(src_sha_path)
    expected_src_hashes = parse_source_sha256_file(src_sha_path)
    for fpath_str, fhash in expected_src_hashes.items():
        verify_regular_single_link_sha256(Path(fpath_str), expected_sha256=fhash)

    offline_path = out_dir / "offline_tests.json"
    verify_regular_single_link_sha256(offline_path)
    offline_res = json.loads(offline_path.read_text(encoding="utf-8"))
    validate_offline_evidence(offline_res, out_dir, expected_src_hashes)

    usd_overlay_txt = locked["usd_overlay"][0].read_text(encoding="utf-8", errors="replace")
    if str(locked["usd_base"][0]) not in usd_overlay_txt:
        raise RuntimeError("USD overlay does not reference locked Go2_Piper_measured.usdc")

    # 2) Safe CPU unpack of R7 LIVE PT via contract.py
    ckpt, _ = contract.load_torch_cpu_safe(
        args.checkpoint,
        allowed_root=E_ROOT,
        expected_sha256=locked["live_pt"][1],
    )
    if str(ckpt.get("primary_actor_source", "")) != "live" or int(ckpt.get("iteration", -1)) != 80:
        raise RuntimeError(f"Unexpected checkpoint metadata: {ckpt.get('primary_actor_source')}/{ckpt.get('iteration')}")

    from eth_normal_hit.config import EthNormalHitConfig, resolve_robot_usd_path
    from eth_normal_hit.models import ACT_DIM, ACTOR_OBS_DIM, EthBadmintonActor
    from eth_normal_hit.shuttle_perception import quat_rotate, resolve_shuttle_drag_k

    base_cfg = EthNormalHitConfig.from_dict(ckpt["config"])
    if base_cfg.targets.shuttle_physics_mode != "eth_real":
        raise RuntimeError(f"Expected eth_real, got {base_cfg.targets.shuttle_physics_mode}")
    drag_k = resolve_shuttle_drag_k(base_cfg.targets)
    if abs(drag_k - (1.0 / 4.1)) > 1e-6:
        raise RuntimeError(f"Unexpected drag_k={drag_k}")
    if (
        base_cfg.constraints.arm_current_limit_a != 25.0
        or base_cfg.constraints.use_np3o is not False
        or base_cfg.robot.enforce_arm_slew_rate is not False
    ):
        raise RuntimeError("Unexpected R7 constraint/slew config in PT")

    eval_cfg = EthNormalHitConfig.from_dict(base_cfg.to_dict())
    eval_cfg.robot_usd_path = "measured_calibrated"
    if resolve_robot_usd_path(eval_cfg) != locked["usd_overlay"][0]:
        raise RuntimeError("Resolved USD path mismatch")

    eval_cfg.np3o.num_envs = int(args.num_envs)
    eval_cfg.np3o.seed = int(args.base_seed)
    eval_cfg.robot.physics_dt_s = float(args.physics_dt)
    eval_cfg.robot.control_dt_s = float(args.control_dt)
    eval_cfg.physics_device = str(args.device)
    eval_cfg.domain_rand.enabled = False
    eval_cfg.domain_rand.push_enabled = False
    eval_cfg.obs_noise.enabled = False
    eval_cfg.mocap.add_mocap_noise = False
    eval_cfg.curriculum.enabled = False
    eval_cfg.curriculum.initial_difficulty = 1.0
    eval_cfg.targets.standing_env_ratio = 0.0
    eval_cfg.targets.no_target_slot_prob = 0.0
    eval_cfg.targets.post_jump_reset_prob = 0.0

    # 3) Launch ONE headless AppLauncher, ONE 8-env instance, ONE LIVE actor (exact v2/T02 build order).
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("QUADSMASH_DISABLE_APP_SHUTDOWN", "1")
    os.environ.setdefault("QUADSMASH_SKIP_KIT_CLOSE", "1")
    from isaaclab.app import AppLauncher

    _app = AppLauncher({"headless": True}).app

    from eth_normal_hit.eth_normal_hit_env import create_eth_normal_hit_env

    env = create_eth_normal_hit_env(eval_cfg)
    env.eval_deterministic_mocap = True
    env.eval_manual_target_override = False

    actor = EthBadmintonActor(
        obs_dim=int(ckpt.get("actor_obs_dim", ACTOR_OBS_DIM)),
        act_dim=int(ckpt.get("act_dim", ACT_DIM)),
        hidden_dims=base_cfg.np3o.actor_hidden_dims,
        activation=base_cfg.np3o.activation,
        use_layer_norm=base_cfg.np3o.use_layer_norm,
        decoupled_leg_arm_heads=base_cfg.np3o.decoupled_leg_arm_heads,
        use_tanh_action_bound=base_cfg.robot.use_tanh_action_bound,
        state_dependent_std=base_cfg.np3o.state_dependent_std,
        init_leg_noise_std=base_cfg.np3o.init_leg_noise_std,
        init_arm_noise_std=base_cfg.np3o.init_arm_noise_std,
        min_log_std=base_cfg.np3o.min_log_std,
        max_log_std=base_cfg.np3o.max_log_std,
    ).to(args.device)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    actor.eval()

    # 4) Verify exact 18-joint order, arm & leg actuator PD params, caps, limits, feet, sensors.
    j_ids_chk, j_names_chk = env.robot.find_joints(list(ta.EXPECTED_JOINTS_18), preserve_order=True)
    if tuple(j_names_chk) != ta.EXPECTED_JOINTS_18 or list(j_ids_chk) != list(env.joint_ids):
        raise RuntimeError(f"Joint order verification failed: {j_names_chk}")
    leg_joint_names = tuple(j_names_chk[:12])
    arm_joint_names = tuple(j_names_chk[12:])
    if leg_joint_names != LEG_JOINTS_12 or arm_joint_names != arm_guard.JOINTS:
        raise RuntimeError("Arm or leg joint name order mismatch")
    if tuple(env.foot_names_ordered) != ta.EXPECTED_FEET_4:
        raise RuntimeError(f"Foot order verification failed: {env.foot_names_ordered}")

    leg_ids = list(env.joint_ids[:12])
    arm_ids = list(env.joint_ids[12:])
    all_ids_18 = list(env.joint_ids)
    default_q18_f32 = env.default_q18.detach().cpu().numpy().astype(np.float32)
    limits18_f32 = env.limits18.detach().cpu().numpy().astype(np.float32)

    arm_kp_sim = env.robot.data.joint_stiffness[:, arm_ids].detach().cpu().numpy()
    arm_kd_sim = env.robot.data.joint_damping[:, arm_ids].detach().cpu().numpy()
    arm_eff_sim = env.robot.data.joint_effort_limits[:, arm_ids].detach().cpu().numpy()
    arm_vel_sim = env.robot.data.joint_vel_limits[:, arm_ids].detach().cpu().numpy()
    leg_kp_sim = env.robot.data.joint_stiffness[:, leg_ids].detach().cpu().numpy()
    leg_kd_sim = env.robot.data.joint_damping[:, leg_ids].detach().cpu().numpy()
    leg_eff_sim = env.robot.data.joint_effort_limits[:, leg_ids].detach().cpu().numpy()
    leg_vel_sim = env.robot.data.joint_vel_limits[:, leg_ids].detach().cpu().numpy()
    if not (
        np.allclose(arm_kp_sim, ARM_KP_F64, atol=1e-5)
        and np.allclose(arm_kd_sim, ARM_KD_F64, atol=1e-5)
        and np.allclose(arm_eff_sim, ARM_EFFORT_F64, atol=1e-5)
        and np.allclose(arm_vel_sim, ARM_SPEED_F64, atol=1e-5)
        and np.allclose(leg_kp_sim, LEG_KP_F64, atol=1e-5)
        and np.allclose(leg_kd_sim, LEG_KD_F64, atol=1e-5)
        and np.allclose(leg_eff_sim, LEG_EFFORT_F64, atol=1e-5)
        and np.allclose(leg_vel_sim, LEG_SPEED_F64, atol=1e-5)
        and np.allclose(np.asarray(env.eth_cfg.constraints.arm_motor_constants_nm_per_a), ARM_KM_F64, atol=1e-6)
        and abs(float(env.eth_cfg.constraints.arm_bus_voltage_v) - ARM_VBUS_F64) < 1e-6
        and abs(float(env.eth_cfg.constraints.leg_motor_constant_nm_per_a) - LEG_KM_NM_PER_A) < 1e-6
        and abs(float(env.eth_cfg.constraints.leg_bus_voltage_v) - LEG_BUS_VOLTAGE_V) < 1e-6
        and abs(float(env.eth_cfg.robot.arm_action_scale_rad) - ARM_ACTION_SCALE_RAD) < 1e-6
        and abs(float(env.eth_cfg.robot.leg_action_scale_rad) - LEG_ACTION_SCALE_RAD) < 1e-6
        and not bool(env.use_delay.any().item())
        and float(env.robot.data.joint_vel_target[:, all_ids_18].abs().max().item()) == 0.0
        and float(env.robot.data.joint_effort_target[:, all_ids_18].abs().max().item()) == 0.0
    ):
        raise RuntimeError("Arm or leg actuator parameter / zero vel & effort target verification failed")

    q_min_leg_f32 = np.maximum(limits18_f32[:12, 0], default_q18_f32[:12] - np.float32(LEG_ACTION_SCALE_RAD))
    q_max_leg_f32 = np.minimum(limits18_f32[:12, 1], default_q18_f32[:12] + np.float32(LEG_ACTION_SCALE_RAD))
    q_min_arm_f32 = np.maximum(limits18_f32[12:, 0], default_q18_f32[12:] - np.float32(ARM_ACTION_SCALE_RAD))
    q_max_arm_f32 = np.minimum(limits18_f32[12:, 1], default_q18_f32[12:] + np.float32(ARM_ACTION_SCALE_RAD))

    sensor_group_names = ("body_ground_contact", "arm_ground_contact", "tool_ground_contact")
    part_names: list[str] = []
    for gname, s in zip(sensor_group_names, env.ground_sensors):
        for bn in list(s.body_names):
            part_names.append(f"{gname}:{bn}")

    n = int(env.num_envs)
    dev = env.device
    decim = int(env.cfg.decimation)
    n_ticks = int(args.ticks)
    n_sub = n_ticks * decim
    num_parts = len(part_names)
    ring = ta.AuditRingBuffer(n, capacity=ta.RING_CAPACITY, num_ground_parts=num_parts, device=dev)

    thresholds = ta.TerminationThresholds(
        body_ground_force_n=1.0,
        terminate_on_body_ground=bool(env.eth_cfg.terminate_on_body_ground),
        min_base_height_m=float(env.eth_cfg.min_base_height_m),
        max_roll_deg=float(env.eth_cfg.max_roll_deg),
        max_pitch_deg=float(env.eth_cfg.max_pitch_deg),
        max_episode_length=int(env.max_episode_length),
    )

    restitution = float(env.eth_cfg.targets.shuttle_restitution)
    tangential_retention = float(env.eth_cfg.targets.shuttle_tangential_retention)

    def _alloc_arm_buffers() -> dict[str, np.ndarray]:
        return {
            # Arm 6-axis arrays (full v2 evidence preserved)
            "q_request_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "q_send_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "q_pre_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "qd_pre_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "q_post_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "qd_post_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "tau_computed_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "tau_applied_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "tau_planned_arm": np.zeros((n_sub, n, 6), dtype=np.float32),
            "U_env_arm": np.zeros((n_sub, n, 6), dtype=np.float64),
            "B_req_a": np.zeros((n_sub, n), dtype=np.float64),
            "B_send_f32_a": np.zeros((n_sub, n), dtype=np.float64),
            "B_send_f64_a": np.zeros((n_sub, n), dtype=np.float64),
            "envelope_exceeded_axis": np.zeros((n_sub, n, 6), dtype=np.bool_),
            "envelope_exceeded_any": np.zeros((n_sub, n), dtype=np.bool_),
            "alpha": np.ones((n_sub, n), dtype=np.float64),
            "power_limited": np.zeros((n_sub, n), dtype=np.bool_),
            # Leg 12-axis arrays (full T06-v3 evidence + legacy scalar keys preserved)
            "q_request_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "q_send_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "q_pre_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "qd_pre_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "q_post_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "qd_post_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "tau_computed_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "tau_applied_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "tau_planned_leg": np.zeros((n_sub, n, 12), dtype=np.float32),
            "leg_B_req_a": np.zeros((n_sub, n), dtype=np.float64),
            "leg_B_send_f32_a": np.zeros((n_sub, n), dtype=np.float64),
            "leg_B_send_f64_a": np.zeros((n_sub, n), dtype=np.float64),
            "leg_alpha": np.ones((n_sub, n), dtype=np.float64),
            "leg_power_limited": np.zeros((n_sub, n), dtype=np.bool_),
            "leg_sum12_tau_nm": np.zeros((n_sub, n), dtype=np.float32),
            "leg_current_signed_a": np.zeros((n_sub, n), dtype=np.float32),
            "leg_current_cons_a": np.zeros((n_sub, n), dtype=np.float32),
            # Shared indexing & masks
            "episode_id": np.zeros((n_sub, n), dtype=np.int32),
            "episode_tick": np.zeros((n_sub, n), dtype=np.int32),
            "slot_idx": np.zeros((n_sub, n), dtype=np.int8),
            "phase_code": np.zeros((n_sub, n), dtype=np.int8),
            "hit_mask_substep": np.zeros((n_sub, n), dtype=np.bool_),
            "term_mask_substep": np.zeros((n_sub, n), dtype=np.bool_),
            "trunc_mask_substep": np.zeros((n_sub, n), dtype=np.bool_),
            "local_tick": np.zeros((n_sub,), dtype=np.int32),
            "substep_in_tick": np.zeros((n_sub,), dtype=np.int8),
            "sim_substep": np.zeros((n_sub,), dtype=np.int64),
            "action_seq": np.zeros((n_sub,), dtype=np.int32),
            # Control-tick action feedback arrays
            "act18_orig_arm": np.zeros((n_ticks, n, 6), dtype=np.float32),
            "act18_fb_arm": np.zeros((n_ticks, n, 6), dtype=np.float32),
            "act18_fb_changed": np.zeros((n_ticks, n, 6), dtype=np.bool_),
            "act18_orig_leg": np.zeros((n_ticks, n, 12), dtype=np.float32),
            "act18_fb_leg": np.zeros((n_ticks, n, 12), dtype=np.float32),
            "act18_fb_leg_changed": np.zeros((n_ticks, n, 12), dtype=np.bool_),
        }

    arm_bufs: dict[str, dict[str, np.ndarray]] = {a: _alloc_arm_buffers() for a in args.arms}

    sub_state: dict[str, Any] = {
        "active": False,
        "substep_idx": 0,
        "substep_count": 0,
        "sim_substep_start": 0,
        "last_sim_step_counter": -1,
        "substep_dt_ok": True,
        "apply_calls_in_tick": 0,
        "write_calls_in_tick": 0,
        "arm_guard_cur": None,
        "leg_guard_cur": None,
        "q_pre_arm_cur_f32": None,
        "qd_pre_arm_cur_f32": None,
        "q_pre_leg_cur_f32": None,
        "qd_pre_leg_cur_f32": None,
        "tau_comp_arm_cur_f32": None,
        "tau_app_arm_cur_f32": None,
        "tau_comp_leg_cur_f32": None,
        "tau_app_leg_cur_f32": None,
        "leg_sum12_cur_f32": None,
        "leg_sig_cur_f32": None,
        "leg_cons_cur_f32": None,
        "body_force_max": torch.zeros(n, device=dev),
        "body_force_last": torch.zeros(n, device=dev),
        "body_force_impulse": torch.zeros(n, device=dev),
        "body_force_exceed_cnt": torch.zeros(n, dtype=torch.long, device=dev),
        "body_force_cur_run_ms": torch.zeros(n, device=dev),
        "body_force_max_run_ms": torch.zeros(n, device=dev),
        "body_force_first_exceed": torch.full((n,), -1, dtype=torch.long, device=dev),
        "group_force_max": torch.zeros((n, 3), device=dev),
        "group_force_last": torch.zeros((n, 3), device=dev),
        "group_force_impulse": torch.zeros((n, 3), device=dev),
        "part_force_max": torch.zeros((n, num_parts), device=dev),
        "part_force_last": torch.zeros((n, num_parts), device=dev),
        "part_force_peak_vec": torch.zeros((n, num_parts, 3), device=dev),
        "feet_force_max": torch.zeros((n, 4), device=dev),
        "feet_force_last": torch.zeros((n, 4), device=dev),
    }

    ctx: dict[str, Any] = {
        "arm": "",
        "arm_guard_enabled": True,
        "leg_guard_enabled": False,
        "ledger": None,
        "buf": None,
        "local_tick": 0,
        "in_explicit_arm_reset": False,
        "action_seq": 0,
        "raw_actions": None,
        "clipped_actions": None,
        "orig_cmd_q18": None,
        "orig_act18": None,
        "action_clip_count": None,
        "target_limit_clamp_count": None,
        "pre_dones": None,
        "decoded": None,
        "native_term": None,
        "native_trunc": None,
        "native_body_contact": None,
        "post_rewards_diag": None,
        "post_rewards_bms_s": None,
        "reset_ids_seen": [],
        "reset_called_in_tick": False,
        "safety_error": None,
        "clock_diff_count": 0,
        "action_diff_count": 0,
        "bitmap_diff_count": 0,
        "generation_diff_count": 0,
        "reset_id_diff_count": 0,
        "substep_write_diff_count": 0,
        "cross_channel_diff_count": 0,
        "stable_controls": [],
        "event_counter": 0,
        "ep0_arm_lim_by_env_slot": Counter(),
        "ep0_leg_lim_by_env_slot": Counter(),
        "first_arm_trigger_prefix": {},
        "first_leg_trigger_prefix": None,
    }

    exported_prefixes: dict[str, dict[str, Any]] = {}
    ticks_path = out_dir / "ticks.jsonl"
    shots_path = out_dir / "shots.jsonl"
    term_events_path = out_dir / "term_events.jsonl"
    for p_chk in (ticks_path, shots_path, term_events_path):
        if p_chk.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {p_chk}")

    ticks_fh = open(ticks_path, "x", encoding="utf-8")
    shots_fh = open(shots_path, "x", encoding="utf-8")
    term_events_fh = open(term_events_path, "x", encoding="utf-8")

    # 5) Install fail-fast instance-bound hooks ONCE for both arms.
    orig_pre_physics_step = env._pre_physics_step
    orig_apply_action = env._apply_action
    orig_write_data_to_sim = env.scene.write_data_to_sim
    orig_scene_update = env.scene.update
    orig_get_dones = env._get_dones
    orig_get_rewards = env._get_rewards
    orig_reset_idx = env._reset_idx

    def _reset_substep_accum() -> None:
        sub_state["substep_idx"] = 0
        sub_state["substep_count"] = 0
        sub_state["apply_calls_in_tick"] = 0
        sub_state["write_calls_in_tick"] = 0
        sub_state["sim_substep_start"] = int(env._sim_step_counter) + 1
        sub_state["substep_dt_ok"] = True
        sub_state["body_force_max"].zero_()
        sub_state["body_force_last"].zero_()
        sub_state["body_force_impulse"].zero_()
        sub_state["body_force_exceed_cnt"].zero_()
        sub_state["body_force_cur_run_ms"].zero_()
        sub_state["body_force_max_run_ms"].zero_()
        sub_state["body_force_first_exceed"].fill_(-1)
        sub_state["group_force_max"].zero_()
        sub_state["group_force_last"].zero_()
        sub_state["group_force_impulse"].zero_()
        sub_state["part_force_max"].zero_()
        sub_state["part_force_last"].zero_()
        sub_state["part_force_peak_vec"].zero_()
        sub_state["feet_force_max"].zero_()
        sub_state["feet_force_last"].zero_()

    def hooked_pre_physics_step(actions_18: torch.Tensor) -> None:
        if ctx["safety_error"] is not None:
            raise T06AbortError(ctx["safety_error"])
        ctx["action_seq"] += 1
        ctx["raw_actions"] = actions_18.detach().clone()
        clip_lim = float(env.eth_cfg.robot.action_clip)
        ctx["clipped_actions"] = actions_18.detach().clamp(-clip_lim, clip_lim)
        ctx["action_clip_count"] = (actions_18.detach().abs() > clip_lim).sum(dim=-1).long()
        _reset_substep_accum()
        orig_pre_physics_step(actions_18)

        orig_cmd = env.cmd_q18.detach().clone()
        orig_act = env.act18.detach().clone()
        ctx["orig_cmd_q18"] = orig_cmd
        ctx["orig_act18"] = orig_act

        exec_act = ctx["clipped_actions"]
        leg_tgt = env.default_q18[:12].unsqueeze(0) + LEG_ACTION_SCALE_RAD * exec_act[:, :12]
        arm_tgt = env.default_q18[12:].unsqueeze(0) + ARM_ACTION_SCALE_RAD * exec_act[:, 12:]
        full_unclamped = torch.cat((leg_tgt, arm_tgt), dim=-1)
        full_expected = full_unclamped.clamp(min=env.limits18[:, 0], max=env.limits18[:, 1])
        req_diff = float((orig_cmd - full_expected).abs().max().item())
        if req_diff > 1e-6:
            ctx["action_diff_count"] += 1
            err = {"code": "ERR_REQUEST_MAPPING_MISMATCH", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"]), "max_abs_diff": req_diff}
            ctx["safety_error"] = err
            raise T06AbortError(err)
        ctx["target_limit_clamp_count"] = (
            (full_unclamped < env.limits18[:, 0]) | (full_unclamped > env.limits18[:, 1])
        ).sum(dim=-1).long()
        sub_state["active"] = True

    def hooked_apply_action() -> None:
        if ctx["safety_error"] is not None:
            raise T06AbortError(ctx["safety_error"])
        if sub_state["active"]:
            d = env.robot.data
            q_pre_arm = d.joint_pos[:, arm_ids].detach().cpu().numpy().astype(np.float32)
            qd_pre_arm = d.joint_vel[:, arm_ids].detach().cpu().numpy().astype(np.float32)
            q_req_arm = ctx["orig_cmd_q18"][:, 12:].detach().cpu().numpy().astype(np.float32)

            q_pre_leg = d.joint_pos[:, leg_ids].detach().cpu().numpy().astype(np.float32)
            qd_pre_leg = d.joint_vel[:, leg_ids].detach().cpu().numpy().astype(np.float32)
            q_req_leg = ctx["orig_cmd_q18"][:, :12].detach().cpu().numpy().astype(np.float32)

            try:
                arm_out, leg_out = guard_pre_apply_dispatch(
                    arm_name=ctx["arm"],
                    arm_guard_enabled=ctx["arm_guard_enabled"],
                    leg_guard_enabled=ctx["leg_guard_enabled"],
                    local_tick=int(ctx["local_tick"]),
                    substep_in_tick=int(sub_state["substep_idx"]),
                    q_req_arm_f32=q_req_arm,
                    q_pre_arm_f32=q_pre_arm,
                    qd_pre_arm_f32=qd_pre_arm,
                    q_min_arm_f32=q_min_arm_f32,
                    q_max_arm_f32=q_max_arm_f32,
                    arm_joint_names=arm_joint_names,
                    q_req_leg_f32=q_req_leg,
                    q_pre_leg_f32=q_pre_leg,
                    qd_pre_leg_f32=qd_pre_leg,
                    q_min_leg_f32=q_min_leg_f32,
                    q_max_leg_f32=q_max_leg_f32,
                    leg_joint_names=leg_joint_names,
                    arm_plan_a=float(args.plan_a),
                    arm_hard_a=float(args.hard_a),
                    leg_plan_a=float(args.leg_plan_a),
                    leg_hard_a=float(args.leg_hard_a),
                    prior_error=ctx["safety_error"],
                )
            except T06AbortError as exc:
                ctx["safety_error"] = exc.reason
                raise

            # Commit arm target ONLY to [:, 12:] and verify legs [:, :12] strictly unchanged!
            leg_snap_before_arm = env.cmd_q18[:, :12].detach().clone()
            env.cmd_q18[:, 12:] = torch.as_tensor(arm_out["q_send_f32"], device=dev, dtype=env.cmd_q18.dtype)
            if not torch.equal(env.cmd_q18[:, :12], leg_snap_before_arm):
                ctx["cross_channel_diff_count"] += 1
                err = {"code": "ERR_ARM_WRITE_MODIFIED_LEGS", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"]), "substep_in_tick": int(sub_state["substep_idx"])}
                ctx["safety_error"] = err
                raise T06AbortError(err)

            # Commit leg target ONLY when leg_guard_enabled=True and verify arm [:, 12:] strictly unchanged!
            if ctx["leg_guard_enabled"]:
                arm_snap_before_leg = env.cmd_q18[:, 12:].detach().clone()
                env.cmd_q18[:, :12] = torch.as_tensor(leg_out["q_send_f32"], device=dev, dtype=env.cmd_q18.dtype)
                if not torch.equal(env.cmd_q18[:, 12:], arm_snap_before_leg):
                    ctx["cross_channel_diff_count"] += 1
                    err = {"code": "ERR_LEG_WRITE_MODIFIED_ARM", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"]), "substep_in_tick": int(sub_state["substep_idx"])}
                    ctx["safety_error"] = err
                    raise T06AbortError(err)
            else:
                if not torch.equal(env.cmd_q18[:, :12], ctx["orig_cmd_q18"][:, :12]):
                    ctx["cross_channel_diff_count"] += 1
                    err = {"code": "ERR_BASELINE_LEG_CMD_MUTATED", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"]), "substep_in_tick": int(sub_state["substep_idx"])}
                    ctx["safety_error"] = err
                    raise T06AbortError(err)

            sub_state["arm_guard_cur"] = arm_out
            sub_state["leg_guard_cur"] = leg_out
            sub_state["q_pre_arm_cur_f32"] = q_pre_arm
            sub_state["qd_pre_arm_cur_f32"] = qd_pre_arm
            sub_state["q_pre_leg_cur_f32"] = q_pre_leg
            sub_state["qd_pre_leg_cur_f32"] = qd_pre_leg
            sub_state["apply_calls_in_tick"] += 1
        orig_apply_action()

    def hooked_write_data_to_sim() -> None:
        if ctx["safety_error"] is not None:
            raise T06AbortError(ctx["safety_error"])
        orig_write_data_to_sim()
        if not sub_state["active"]:
            return

        sub_state["write_calls_in_tick"] += 1
        d = env.robot.data
        arm_cur = sub_state["arm_guard_cur"]
        leg_cur = sub_state["leg_guard_cur"]
        sim_tgt_arm = env.robot._joint_pos_target_sim[:, arm_ids].detach().cpu().numpy().astype(np.float32)
        sim_tgt_leg = env.robot._joint_pos_target_sim[:, leg_ids].detach().cpu().numpy().astype(np.float32)
        orig_leg_f32 = ctx["orig_cmd_q18"][:, :12].detach().cpu().numpy().astype(np.float32)
        vel_tgt_max = float(env.robot._joint_vel_target_sim[:, all_ids_18].abs().max().item())
        eff_tgt_max = float(env.robot._joint_effort_target_sim[:, all_ids_18].abs().max().item())
        tau_comp_arm = d.computed_torque[:, arm_ids].detach().cpu().numpy().astype(np.float32)
        tau_app_arm = d.applied_torque[:, arm_ids].detach().cpu().numpy().astype(np.float32)
        q_w_arm = d.joint_pos[:, arm_ids].detach().cpu().numpy().astype(np.float32)
        qd_w_arm = d.joint_vel[:, arm_ids].detach().cpu().numpy().astype(np.float32)
        tau_comp_leg = d.computed_torque[:, leg_ids].detach().cpu().numpy().astype(np.float32)
        tau_app_leg = d.applied_torque[:, leg_ids].detach().cpu().numpy().astype(np.float32)
        q_w_leg = d.joint_pos[:, leg_ids].detach().cpu().numpy().astype(np.float32)
        qd_w_leg = d.joint_vel[:, leg_ids].detach().cpu().numpy().astype(np.float32)

        try:
            guard_post_write_verify(
                arm_name=ctx["arm"],
                arm_guard_enabled=ctx["arm_guard_enabled"],
                leg_guard_enabled=ctx["leg_guard_enabled"],
                local_tick=int(ctx["local_tick"]),
                substep_in_tick=int(sub_state["substep_idx"]),
                sim_tgt_arm_f32=sim_tgt_arm,
                expected_arm_f32=arm_cur["q_send_f32"],
                sim_tgt_leg_f32=sim_tgt_leg,
                expected_leg_f32=leg_cur["q_send_f32"],
                orig_leg_req_f32=orig_leg_f32,
                vel_tgt_all18_max_abs=vel_tgt_max,
                eff_tgt_all18_max_abs=eff_tgt_max,
                q_write_arm_f32=q_w_arm,
                qd_write_arm_f32=qd_w_arm,
                q_pre_arm_f32=sub_state["q_pre_arm_cur_f32"],
                qd_pre_arm_f32=sub_state["qd_pre_arm_cur_f32"],
                tau_applied_arm_f32=tau_app_arm,
                q_write_leg_f32=q_w_leg,
                qd_write_leg_f32=qd_w_leg,
                q_pre_leg_f32=sub_state["q_pre_leg_cur_f32"],
                qd_pre_leg_f32=sub_state["qd_pre_leg_cur_f32"],
                tau_applied_leg_f32=tau_app_leg,
                u64_arm=arm_cur["U"],
                arm_plan_a=float(args.plan_a),
                arm_hard_a=float(args.hard_a),
                leg_plan_a=float(args.leg_plan_a),
                leg_hard_a=float(args.leg_hard_a),
            )
        except T06AbortError as exc:
            ctx["substep_write_diff_count"] += 1
            ctx["safety_error"] = exc.reason
            raise

        leg_sig, _, leg_cons, _, _, _ = compute_leg_currents_three_ways(tau_app_leg.astype(np.float64), qd_w_leg.astype(np.float64))
        sub_state["tau_comp_arm_cur_f32"] = tau_comp_arm
        sub_state["tau_app_arm_cur_f32"] = tau_app_arm
        sub_state["tau_comp_leg_cur_f32"] = tau_comp_leg
        sub_state["tau_app_leg_cur_f32"] = tau_app_leg
        sub_state["leg_sum12_cur_f32"] = np.abs(tau_app_leg).sum(axis=-1).astype(np.float32)
        sub_state["leg_sig_cur_f32"] = leg_sig.astype(np.float32)
        sub_state["leg_cons_cur_f32"] = leg_cons.astype(np.float32)

    def hooked_scene_update(dt: float) -> None:
        orig_scene_update(dt)
        if not sub_state["active"]:
            return
        if ctx["safety_error"] is not None:
            raise T06AbortError(ctx["safety_error"])
        sub_idx = int(sub_state["substep_count"])
        cur_counter = int(env._sim_step_counter)
        if abs(float(dt) - float(args.physics_dt)) > 1e-9:
            sub_state["substep_dt_ok"] = False
        if sub_state["last_sim_step_counter"] >= 0 and cur_counter != sub_state["last_sim_step_counter"] + 1:
            sub_state["substep_dt_ok"] = False
        sub_state["last_sim_step_counter"] = cur_counter

        gf_list: list[torch.Tensor] = []
        p_norms_all: list[torch.Tensor] = []
        p_vecs_all: list[torch.Tensor] = []
        for s in env.ground_sensors:
            fm = s.data.force_matrix_w
            p_norm = fm.norm(dim=-1).sum(dim=-1)
            p_vec = fm.sum(dim=2)
            gf_list.append(p_norm.sum(dim=-1))
            p_norms_all.append(p_norm)
            p_vecs_all.append(p_vec)
        g_stack = torch.stack(gf_list, dim=-1)
        tot_f = g_stack.sum(dim=-1)
        p_norm_cat = torch.cat(p_norms_all, dim=-1)
        p_vec_cat = torch.cat(p_vecs_all, dim=1)

        sub_state["body_force_last"].copy_(tot_f)
        torch.maximum(sub_state["body_force_max"], tot_f, out=sub_state["body_force_max"])
        sub_state["body_force_impulse"] += tot_f * float(dt)
        exc = tot_f > float(thresholds.body_ground_force_n)
        sub_state["body_force_exceed_cnt"] += exc.long()
        sub_state["body_force_cur_run_ms"] = torch.where(
            exc, sub_state["body_force_cur_run_ms"] + float(dt) * 1000.0, torch.zeros_like(sub_state["body_force_cur_run_ms"])
        )
        torch.maximum(sub_state["body_force_max_run_ms"], sub_state["body_force_cur_run_ms"], out=sub_state["body_force_max_run_ms"])
        first_hit = exc & (sub_state["body_force_first_exceed"] < 0)
        sub_state["body_force_first_exceed"] = torch.where(
            first_hit, torch.full_like(sub_state["body_force_first_exceed"], sub_idx), sub_state["body_force_first_exceed"]
        )
        sub_state["group_force_last"].copy_(g_stack)
        torch.maximum(sub_state["group_force_max"], g_stack, out=sub_state["group_force_max"])
        sub_state["group_force_impulse"] += g_stack * float(dt)
        is_new_part_peak = p_norm_cat > sub_state["part_force_max"]
        sub_state["part_force_last"].copy_(p_norm_cat)
        sub_state["part_force_max"] = torch.where(is_new_part_peak, p_norm_cat, sub_state["part_force_max"])
        sub_state["part_force_peak_vec"] = torch.where(
            is_new_part_peak.unsqueeze(-1), p_vec_cat, sub_state["part_force_peak_vec"]
        )
        ff = env.feet_contact.data.net_forces_w.norm(dim=-1)[:, env.sensor_foot_perm]
        sub_state["feet_force_last"].copy_(ff)
        torch.maximum(sub_state["feet_force_max"], ff, out=sub_state["feet_force_max"])

        if sub_idx < decim:
            g_sub = (int(ctx["local_tick"]) - 1) * decim + sub_idx
            buf = ctx["buf"]
            d = env.robot.data
            q_post_arm = d.joint_pos[:, arm_ids].detach().cpu().numpy().astype(np.float32)
            qd_post_arm = d.joint_vel[:, arm_ids].detach().cpu().numpy().astype(np.float32)
            q_post_leg = d.joint_pos[:, leg_ids].detach().cpu().numpy().astype(np.float32)
            qd_post_leg = d.joint_vel[:, leg_ids].detach().cpu().numpy().astype(np.float32)
            q_req_arm = ctx["orig_cmd_q18"][:, 12:].detach().cpu().numpy().astype(np.float32)
            q_req_leg = ctx["orig_cmd_q18"][:, :12].detach().cpu().numpy().astype(np.float32)
            ledger: ta.ShotAndEpisodeLedger = ctx["ledger"]
            arm_cur = sub_state["arm_guard_cur"]
            leg_cur = sub_state["leg_guard_cur"]

            exc_axis = np.abs(qd_post_arm.astype(np.float64)) > arm_cur["U"]
            buf["q_request_arm"][g_sub] = q_req_arm
            buf["q_send_arm"][g_sub] = arm_cur["q_send_f32"]
            buf["q_pre_arm"][g_sub] = sub_state["q_pre_arm_cur_f32"]
            buf["qd_pre_arm"][g_sub] = sub_state["qd_pre_arm_cur_f32"]
            buf["q_post_arm"][g_sub] = q_post_arm
            buf["qd_post_arm"][g_sub] = qd_post_arm
            buf["tau_computed_arm"][g_sub] = sub_state["tau_comp_arm_cur_f32"]
            buf["tau_applied_arm"][g_sub] = sub_state["tau_app_arm_cur_f32"]
            buf["tau_planned_arm"][g_sub] = arm_cur["tau_f32"]
            buf["U_env_arm"][g_sub] = arm_cur["U"]
            buf["B_req_a"][g_sub] = arm_cur["B_req_a"]
            buf["B_send_f32_a"][g_sub] = arm_cur["B_send_f32_a"]
            buf["B_send_f64_a"][g_sub] = arm_cur["B_send_f64_a"]
            buf["envelope_exceeded_axis"][g_sub] = exc_axis
            buf["envelope_exceeded_any"][g_sub] = exc_axis.any(axis=-1)
            buf["alpha"][g_sub] = arm_cur["alpha"]
            buf["power_limited"][g_sub] = arm_cur["active"]

            buf["q_request_leg"][g_sub] = q_req_leg
            buf["q_send_leg"][g_sub] = leg_cur["q_send_f32"]
            buf["q_pre_leg"][g_sub] = sub_state["q_pre_leg_cur_f32"]
            buf["qd_pre_leg"][g_sub] = sub_state["qd_pre_leg_cur_f32"]
            buf["q_post_leg"][g_sub] = q_post_leg
            buf["qd_post_leg"][g_sub] = qd_post_leg
            buf["tau_computed_leg"][g_sub] = sub_state["tau_comp_leg_cur_f32"]
            buf["tau_applied_leg"][g_sub] = sub_state["tau_app_leg_cur_f32"]
            buf["tau_planned_leg"][g_sub] = leg_cur["tau_f32"]
            buf["leg_B_req_a"][g_sub] = leg_cur["B_req_a"]
            buf["leg_B_send_f32_a"][g_sub] = leg_cur["B_send_f32_a"]
            buf["leg_B_send_f64_a"][g_sub] = leg_cur["B_send_f64_a"]
            buf["leg_alpha"][g_sub] = leg_cur["alpha"]
            buf["leg_power_limited"][g_sub] = leg_cur["active"]
            buf["leg_sum12_tau_nm"][g_sub] = sub_state["leg_sum12_cur_f32"]
            buf["leg_current_signed_a"][g_sub] = sub_state["leg_sig_cur_f32"]
            buf["leg_current_cons_a"][g_sub] = sub_state["leg_cons_cur_f32"]

            buf["episode_id"][g_sub] = np.asarray(ledger.episode_id, dtype=np.int32)
            buf["local_tick"][g_sub] = int(ctx["local_tick"])
            buf["substep_in_tick"][g_sub] = int(sub_idx)
            buf["sim_substep"][g_sub] = int(cur_counter)
            buf["action_seq"][g_sub] = int(ctx["action_seq"])

            # Last substep feedback BEFORE _get_dones / _get_rewards / _get_observations:
            # 1) Arm feedback on BOTH arms (since arm_guard_enabled=True on both!), verifying legs untouched!
            # 2) Leg feedback ONLY when leg_guard_enabled=True, verifying arm untouched!
            if sub_idx == decim - 1:
                t_i = int(ctx["local_tick"]) - 1
                orig_act_np = ctx["orig_act18"].detach().cpu().numpy().astype(np.float32)
                orig_cmd_np = ctx["orig_cmd_q18"].detach().cpu().numpy().astype(np.float32)
                buf["act18_orig_arm"][t_i] = orig_act_np[:, 12:]
                buf["act18_orig_leg"][t_i] = orig_act_np[:, :12]

                fb_arm_act18, arm_chg, _ = compute_act18_feedback(
                    orig_act_np, orig_cmd_np, arm_cur["q_send_f32"], default_q18_f32, arm_scale=ARM_ACTION_SCALE_RAD
                )
                leg_act_before_arm_fb = env.act18[:, :12].detach().clone()
                env.act18[:, 12:] = torch.as_tensor(fb_arm_act18[:, 12:], device=dev, dtype=env.act18.dtype)
                if not torch.equal(env.act18[:, :12], leg_act_before_arm_fb):
                    ctx["cross_channel_diff_count"] += 1
                    err = {"code": "ERR_ARM_ACT18_FB_MODIFIED_LEGS", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"])}
                    ctx["safety_error"] = err
                    raise T06AbortError(err)
                buf["act18_fb_arm"][t_i] = fb_arm_act18[:, 12:]
                buf["act18_fb_changed"][t_i] = arm_chg

                if ctx["leg_guard_enabled"]:
                    cur_act_np = env.act18.detach().cpu().numpy().astype(np.float32)
                    fb_leg_act18, leg_chg, _ = compute_act18_leg_feedback(
                        cur_act_np, orig_cmd_np, leg_cur["q_send_f32"], default_q18_f32, leg_scale=LEG_ACTION_SCALE_RAD
                    )
                    arm_act_before_leg_fb = env.act18[:, 12:].detach().clone()
                    env.act18[:, :12] = torch.as_tensor(fb_leg_act18[:, :12], device=dev, dtype=env.act18.dtype)
                    if not torch.equal(env.act18[:, 12:], arm_act_before_leg_fb):
                        ctx["cross_channel_diff_count"] += 1
                        err = {"code": "ERR_LEG_ACT18_FB_MODIFIED_ARM", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"])}
                        ctx["safety_error"] = err
                        raise T06AbortError(err)
                    buf["act18_fb_leg"][t_i] = fb_leg_act18[:, :12]
                    buf["act18_fb_leg_changed"][t_i] = leg_chg
                else:
                    if not torch.equal(env.act18[:, :12], ctx["orig_act18"][:, :12]):
                        ctx["cross_channel_diff_count"] += 1
                        err = {"code": "ERR_BASELINE_LEG_ACT18_MUTATED", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"])}
                        ctx["safety_error"] = err
                        raise T06AbortError(err)
                    buf["act18_fb_leg"][t_i] = orig_act_np[:, :12]
                    buf["act18_fb_leg_changed"][t_i] = False

        sub_state["substep_count"] = sub_idx + 1
        sub_state["substep_idx"] = sub_idx + 1

    def hooked_get_dones() -> tuple[torch.Tensor, torch.Tensor]:
        sub_state["active"] = False
        if ctx["safety_error"] is not None:
            raise T06AbortError(ctx["safety_error"])
        d = env.robot.data
        elapsed = env.episode_length_buf.float() * env.step_dt
        sched_pre = env.scheduler.current_state(elapsed)

        f_mats = [s.data.force_matrix_w.detach().clone() for s in env.ground_sensors]
        q18_now = d.joint_pos[:, env.joint_ids].detach().clone()
        qd18_now = d.joint_vel[:, env.joint_ids].detach().clone()
        tau18_now = d.applied_torque[:, env.joint_ids].detach().clone()
        root_pos_w = d.root_pos_w.detach().clone()
        root_quat_w = d.root_quat_w.detach().clone()
        root_state_w = d.root_state_w.detach().clone()
        joint_pos_all = d.joint_pos.detach().clone()
        ep_len_buf = env.episode_length_buf.detach().clone()

        snapshot = {
            "root_pos_w": root_pos_w,
            "root_quat_w": root_quat_w,
            "root_state_w": root_state_w,
            "joint_pos": joint_pos_all,
            "ground_force_matrices_w": f_mats,
            "episode_length_buf": ep_len_buf,
            "joint_vel": d.joint_vel.detach().clone(),
            "applied_torque": d.applied_torque.detach().clone(),
            "actions": ctx["raw_actions"],
            "feet_net_forces_w": env.feet_contact.data.net_forces_w.detach().clone(),
        }
        dec = ta.decode(snapshot, thresholds)

        native_term, native_trunc = orig_get_dones()
        native_term_c = native_term.detach().clone()
        native_trunc_c = native_trunc.detach().clone()
        native_bc_c = env.body_contact_now.detach().clone()

        term_mismatch = native_term_c != dec["term_union"]
        trunc_mismatch = native_trunc_c != dec["timeout"]
        bc_mismatch = native_bc_c != dec["body_force_exceeded_ungated"]
        if bool(term_mismatch.any() or trunc_mismatch.any() or bc_mismatch.any()):
            ctx["bitmap_diff_count"] += int((term_mismatch | trunc_mismatch | bc_mismatch).sum().item())
            err = {"code": "ERR_BITMAP_PARITY_MISMATCH", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"])}
            ctx["safety_error"] = err
            raise T06AbortError(err)

        if bool(dec["any_aux_nonfinite"].any()) or bool(dec["bit4_root_nonfinite"].any()) or bool(dec["bit5_joint_nonfinite"].any()):
            err = {"code": "ERR_NONFINITE_STATE_OR_TENSOR", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"])}
            ctx["safety_error"] = err
            raise T06AbortError(err)

        base_pos_court = root_pos_w - env.scene.env_origins
        base_quat = d.root_link_quat_w.detach().clone()
        omega_w = d.root_com_ang_vel_w.detach().clone()
        base_vel_w = d.root_com_lin_vel_w.detach().clone() - torch.linalg.cross(
            omega_w, quat_rotate(base_quat, d.body_com_pos_b[:, 0].detach().clone())
        )
        com_pos_w = (env.mass_weights[:, :, None] * d.body_com_pos_w.detach().clone()).sum(dim=1)
        com_vel_w = (env.mass_weights[:, :, None] * d.body_com_lin_vel_w.detach().clone()).sum(dim=1)
        ee_pos_court = d.body_link_pos_w[:, env.racket_body_id].detach().clone() - env.scene.env_origins
        ee_quat = d.body_link_quat_w[:, env.racket_body_id].detach().clone()
        ee_normal_court = quat_rotate(ee_quat, env.racket_normal_local.expand(n, -1))
        ee_vel_court = d.body_link_lin_vel_w[:, env.racket_body_id].detach().clone()
        foot_z_w = d.body_pos_w[:, env.foot_ids_ordered, 2].detach().clone()

        sig_a, abs_a, cons_a, _, _ = compute_arm_currents_three_ways(
            tau18_now[:, 12:].detach().cpu().numpy(), qd18_now[:, 12:].detach().cpu().numpy()
        )
        sum12_now = tau18_now[:, :12].abs().sum(dim=-1)

        ctx["decoded"] = dec
        ctx["native_term"] = native_term_c
        ctx["native_trunc"] = native_trunc_c
        ctx["native_body_contact"] = native_bc_c
        ctx["pre_dones"] = {
            "episode_length_buf": ep_len_buf,
            "slot_idx": env.scheduler.slot_idx.detach().clone(),
            "traj_ids": env.scheduler.traj_ids.detach().clone(),
            "target_times": env.scheduler.target_times.detach().clone(),
            "target_active": env.scheduler.target_active.detach().clone(),
            "hit_fired": env.scheduler.hit_fired.detach().clone(),
            "target_pos_all": env.scheduler.target_pos.detach().clone(),
            "target_normal_all": env.scheduler.target_normal.detach().clone(),
            "target_vel_all": env.scheduler.target_vel.detach().clone(),
            "incoming_vel_all": env.scheduler.incoming_vel.detach().clone(),
            "target_zone_id_all": env.scheduler.target_zone_id.detach().clone(),
            "target_aim_xy_all": env.scheduler.target_aim_xy.detach().clone(),
            "sched_cur": {k: v.detach().clone() for k, v in sched_pre.items()},
            "root_pos_w": root_pos_w,
            "base_pos_court": base_pos_court,
            "root_quat_w": root_quat_w,
            "base_lin_vel_w": base_vel_w,
            "base_ang_vel_w": omega_w,
            "com_pos_w": com_pos_w,
            "com_vel_w": com_vel_w,
            "ee_pos_court": ee_pos_court,
            "ee_normal_court": ee_normal_court,
            "ee_vel_court": ee_vel_court,
            "foot_z_w": foot_z_w,
            "observed_foot_contact": env.observed_foot_contact.detach().clone(),
            "q18": q18_now,
            "qd18": qd18_now,
            "tau18": tau18_now,
            "arm_current_signed_a": torch.as_tensor(sig_a, device=dev, dtype=torch.float32),
            "arm_current_abs_a": torch.as_tensor(abs_a, device=dev, dtype=torch.float32),
            "arm_current_pos_power_a": torch.as_tensor(cons_a, device=dev, dtype=torch.float32),
            "sum12_tau_nm": sum12_now,
        }
        return native_term, native_trunc

    def _push_current_tick_to_ring(bms_cont_surge_s: torch.Tensor) -> None:
        pre = ctx["pre_dones"]
        dec = ctx["decoded"]
        ledger: ta.ShotAndEpisodeLedger = ctx["ledger"]
        ep_ids_t = torch.tensor(ledger.episode_id, dtype=torch.long, device=dev)
        lt_t = torch.full((n,), int(ctx["local_tick"]), dtype=torch.long, device=dev)
        sub_s_t = torch.full((n,), int(sub_state["sim_substep_start"]), dtype=torch.long, device=dev)
        sub_e_t = torch.full((n,), int(env._sim_step_counter), dtype=torch.long, device=dev)
        aseq_t = torch.full((n,), int(ctx["action_seq"]), dtype=torch.long, device=dev)
        rpy_deg = torch.stack(
            (dec["raw_values"]["roll_deg"], dec["raw_values"]["pitch_deg"], dec["raw_values"]["yaw_deg"]), dim=-1
        )
        rows = torch.arange(n, device=dev)
        s_idx = pre["slot_idx"]
        t_zone = pre["target_zone_id_all"][rows, s_idx]

        ring.push(
            {
                "global_tick": lt_t,
                "episode_id": ep_ids_t,
                "episode_tick": pre["episode_length_buf"],
                "sim_substep_start": sub_s_t,
                "sim_substep_end": sub_e_t,
                "action_seq": aseq_t,
                "bitmask": dec["bitmask"],
                "body_force_ungated": dec["body_force_exceeded_ungated"],
                "timeout_flag": dec["timeout"],
                "body_force_last_n": dec["raw_values"]["body_force_n"],
                "body_force_substep_max_n": sub_state["body_force_max"],
                "body_force_impulse_ns": sub_state["body_force_impulse"],
                "body_force_exceed_substeps": sub_state["body_force_exceed_cnt"],
                "body_force_cont_exceed_ms": sub_state["body_force_max_run_ms"],
                "body_force_first_exceed_substep": sub_state["body_force_first_exceed"],
                "group_force_last_n": sub_state["group_force_last"],
                "group_force_max_n": sub_state["group_force_max"],
                "group_force_impulse_ns": sub_state["group_force_impulse"],
                "part_force_max_n": sub_state["part_force_max"],
                "part_force_last_n": sub_state["part_force_last"],
                "part_force_peak_vec_w": sub_state["part_force_peak_vec"],
                "root_pos_w": pre["root_pos_w"],
                "base_pos_court": pre["base_pos_court"],
                "root_quat_w": pre["root_quat_w"],
                "roll_pitch_yaw_deg": rpy_deg,
                "base_lin_vel_w": pre["base_lin_vel_w"],
                "base_ang_vel_w": pre["base_ang_vel_w"],
                "com_pos_w": pre["com_pos_w"],
                "com_vel_w": pre["com_vel_w"],
                "foot_contact": pre["observed_foot_contact"],
                "feet_force_last_n": sub_state["feet_force_last"],
                "feet_force_max_n": sub_state["feet_force_max"],
                "foot_z_w": pre["foot_z_w"],
                "q18": pre["q18"],
                "qd18": pre["qd18"],
                "tau18": pre["tau18"],
                "act_raw18": ctx["raw_actions"],
                "act_clipped18": ctx["clipped_actions"],
                "cmd_q18": env.cmd_q18.detach().clone(),
                "action_clip_count": ctx["action_clip_count"],
                "target_limit_clamp_count": ctx["target_limit_clamp_count"],
                "arm_current_signed_a": pre["arm_current_signed_a"],
                "arm_current_abs_a": pre["arm_current_abs_a"],
                "arm_current_pos_power_a": pre["arm_current_pos_power_a"],
                "sum12_tau_nm": pre["sum12_tau_nm"],
                "bms_cont_surge_s": bms_cont_surge_s,
                "slot_idx": s_idx,
                "time_to_hit_s": pre["sched_cur"]["time_to_hit"],
                "target_pos": pre["sched_cur"]["target_pos"],
                "target_zone_id": t_zone,
                "ee_pos_court": pre["ee_pos_court"],
                "hit_now": pre["sched_cur"]["hit_now"],
            }
        )

    def hooked_get_rewards() -> torch.Tensor:
        rew = orig_get_rewards()
        diag_c = {k: v.detach().clone() for k, v in env.last_diagnostics.items()}
        bms_c = env.bms_monitor.cont_surge_s.detach().clone()
        ctx["post_rewards_diag"] = diag_c
        ctx["post_rewards_bms_s"] = bms_c

        _push_current_tick_to_ring(bms_c)

        pre = ctx["pre_dones"]
        buf = ctx["buf"]
        s0 = (int(ctx["local_tick"]) - 1) * decim
        s1 = s0 + decim
        ep_tick_np = pre["episode_length_buf"].detach().cpu().numpy().astype(np.int32)
        s_idx_t = pre["slot_idx"]
        s_idx_np = s_idx_t.detach().cpu().numpy().astype(np.int8)
        rows = torch.arange(n, device=dev)
        prev_slot_idx = (s_idx_t - 1).clamp_min(0)
        prev_fired = pre["hit_fired"][rows, prev_slot_idx] & (s_idx_t > 0)
        b_spd_t = pre["base_lin_vel_w"][:, :2].norm(dim=-1)
        pcodes_np = ta.classify_phase_codes_vec(
            time_to_hit_s=pre["sched_cur"]["time_to_hit"],
            hit_now=pre["sched_cur"]["hit_now"],
            target_active=pre["sched_cur"]["target_active"],
            slot_idx=s_idx_t,
            prev_slot_hit_fired=prev_fired,
            base_speed_mps=b_spd_t,
        ).detach().cpu().numpy()

        buf["episode_tick"][s0:s1] = ep_tick_np[None, :]
        buf["slot_idx"][s0:s1] = s_idx_np[None, :]
        buf["phase_code"][s0:s1] = pcodes_np[None, :]
        buf["hit_mask_substep"][s1 - 1] = diag_c["hit_mask"].detach().cpu().numpy()
        buf["term_mask_substep"][s1 - 1] = ctx["native_term"].detach().cpu().numpy()
        buf["trunc_mask_substep"][s1 - 1] = ctx["native_trunc"].detach().cpu().numpy()

        ledger: ta.ShotAndEpisodeLedger = ctx["ledger"]
        arm_name = ctx["arm"]
        arm_pl_tick = buf["power_limited"][s0:s1]
        leg_pl_tick = buf["leg_power_limited"][s0:s1]
        for e in range(n):
            cnt_arm = int(arm_pl_tick[:, e].sum())
            if cnt_arm > 0:
                if ctx["leg_guard_enabled"] and ledger.episode_id[e] == 0:
                    ctx["ep0_arm_lim_by_env_slot"][(e, int(s_idx_np[e]))] += cnt_arm
                if arm_name not in ctx["first_arm_trigger_prefix"]:
                    ctx["first_arm_trigger_prefix"][arm_name] = {
                        "arm": arm_name,
                        "env_id": e,
                        "episode_id": ledger.episode_id[e],
                        "local_tick": int(ctx["local_tick"]),
                        "slot_idx": int(s_idx_np[e]),
                        "arm_power_limited_substeps_in_tick": cnt_arm,
                        "prefix": ring.export_env_prefix(e, suite="S3", part_names=part_names),
                    }
            if ctx["leg_guard_enabled"]:
                cnt_leg = int(leg_pl_tick[:, e].sum())
                if cnt_leg > 0:
                    if ledger.episode_id[e] == 0:
                        ctx["ep0_leg_lim_by_env_slot"][(e, int(s_idx_np[e]))] += cnt_leg
                    if ctx["first_leg_trigger_prefix"] is None:
                        ctx["first_leg_trigger_prefix"] = {
                            "arm": arm_name,
                            "env_id": e,
                            "episode_id": ledger.episode_id[e],
                            "local_tick": int(ctx["local_tick"]),
                            "slot_idx": int(s_idx_np[e]),
                            "leg_power_limited_substeps_in_tick": cnt_leg,
                            "prefix": ring.export_env_prefix(e, suite="S3", part_names=part_names),
                        }

        hit_mask_raw = diag_c["hit_mask"]
        if bool(hit_mask_raw.any()):
            for e in torch.where(hit_mask_raw)[0].cpu().tolist():
                ep_id = ledger.episode_id[e]
                s_idx = int(pre["slot_idx"][e].item())
                ep_tick = int(pre["episode_length_buf"][e].item())
                t_now = bool(ctx["native_term"][e].item())
                tr_now = bool(ctx["native_trunc"][e].item())
                anal = ta.evaluate_analytical_return_pure(
                    ee_pos_court=pre["ee_pos_court"][e].cpu().numpy(),
                    ee_normal_court=pre["ee_normal_court"][e].cpu().numpy(),
                    ee_vel_court=pre["ee_vel_court"][e].cpu().numpy(),
                    target_pos_court=pre["target_pos_all"][e, s_idx].cpu().numpy(),
                    target_normal_court=pre["target_normal_all"][e, s_idx].cpu().numpy(),
                    incoming_vel_court=pre["incoming_vel_all"][e, s_idx].cpu().numpy(),
                    drag_k=drag_k,
                    restitution=restitution,
                    tangential_retention=tangential_retention,
                )
                ledger.record_triggered_shot(
                    e, ep_id, s_idx, global_tick=int(ctx["local_tick"]), episode_tick=ep_tick,
                    term_now=t_now, trunc_now=tr_now, analytical=anal,
                )
                if (not t_now) and (not tr_now) and len(ctx["stable_controls"]) < 64:
                    ep_meta = ledger.episode_meta.get(("S3", e, ep_id), {})
                    shot_rec = ledger.shots.get(("S3", e, ep_id, s_idx), {})
                    dec = ctx["decoded"]
                    ctx["stable_controls"].append(
                        {
                            "arm": arm_name,
                            "env_id": e,
                            "episode_id": ep_id,
                            "local_tick": int(ctx["local_tick"]),
                            "slot_idx_1based": s_idx + 1,
                            "post_jump_type": ep_meta.get("init_meta", {}).get("post_jump_type", "unknown"),
                            "displacement_bucket": shot_rec.get("displacement_bucket", "unknown"),
                            "roll_deg": float(dec["raw_values"]["roll_deg"][e].item()),
                            "pitch_deg": float(dec["raw_values"]["pitch_deg"][e].item()),
                            "root_z_m": float(dec["raw_values"]["root_z_m"][e].item()),
                            "body_force_n": float(dec["raw_values"]["body_force_n"][e].item()),
                            "base_speed_mps": float(pre["base_lin_vel_w"][e, :2].norm().item()),
                            "legal_return": anal["legal_return"],
                        }
                    )
        return rew

    def _capture_post_reset_episode_init(env_ids_list: list[int], start_tick: int) -> dict[str, Any] | None:
        ledger: ta.ShotAndEpisodeLedger = ctx["ledger"]
        d = env.robot.data
        roll_r, pitch_r, yaw_r = ta.euler_xyz_from_quat_pure(d.root_quat_w)
        roll_deg = torch.rad2deg(ta.wrap_to_pi_pure(roll_r)).detach().cpu().numpy()
        pitch_deg = torch.rad2deg(ta.wrap_to_pi_pure(pitch_r)).detach().cpu().numpy()
        yaw_deg = torch.rad2deg(ta.wrap_to_pi_pure(yaw_r)).detach().cpu().numpy()
        base_pos_court = (d.root_pos_w - env.scene.env_origins).detach().cpu().numpy()
        root_z = d.root_pos_w[:, 2].detach().cpu().numpy()
        v_xy = d.root_com_lin_vel_w[:, :2].norm(dim=-1).detach().cpu().numpy()
        qd_max = d.joint_vel[:, env.joint_ids].abs().max(dim=-1).values.detach().cpu().numpy()

        t_times_all = env.scheduler.target_times.detach().cpu().numpy()
        t_act_all = env.scheduler.target_active.detach().cpu().numpy()
        t_pos_all = env.scheduler.target_pos.detach().cpu().numpy()
        t_zid_all = env.scheduler.target_zone_id.detach().cpu().numpy()
        t_tid_all = env.scheduler.traj_ids.detach().cpu().numpy()

        pj_types: list[str] = []
        for e in env_ids_list:
            ep_id = ledger.episode_id[e]
            tilt_mag = math.hypot(float(roll_deg[e]), float(pitch_deg[e]))
            vxy_val = float(v_xy[e])
            qd_val = float(qd_max[e])
            pj_type = "inferred_post_jump" if ((tilt_mag >= 4.5) or (vxy_val >= 0.08) or (qd_val > 1e-4)) else "inferred_nominal"
            pj_types.append(pj_type)
            init_meta = {
                "base_xy_m": [float(base_pos_court[e, 0]), float(base_pos_court[e, 1])],
                "root_z_m": float(root_z[e]),
                "roll_deg": float(roll_deg[e]),
                "pitch_deg": float(pitch_deg[e]),
                "yaw_deg": float(yaw_deg[e]),
                "tilt_mag_deg": tilt_mag,
                "init_v_xy_mps": vxy_val,
                "init_qd_abs_max_rad_s": qd_val,
                "post_jump_type": pj_type,
                "post_jump_label_source": "inferred_from_post_reset_state_local_pj_mask_unexposed",
            }
            ledger.register_episode_plan(
                e, ep_id, start_global_tick=start_tick,
                target_times_s=t_times_all[e].tolist(),
                target_active=[bool(x) for x in t_act_all[e].tolist()],
                target_pos=t_pos_all[e].tolist(),
                target_zone_id=[int(x) for x in t_zid_all[e].tolist()],
                traj_ids=[int(x) for x in t_tid_all[e].tolist()],
                init_meta=init_meta,
            )

        if start_tick == 0:
            plan_digest = hashlib.sha256(
                np.ascontiguousarray(t_times_all, dtype=np.float32).tobytes()
                + np.ascontiguousarray(t_tid_all, dtype=np.int64).tobytes()
                + np.ascontiguousarray(t_pos_all, dtype=np.float32).tobytes()
                + np.ascontiguousarray(t_zid_all, dtype=np.int64).tobytes()
            ).hexdigest()
            return {
                "num_envs": len(env_ids_list),
                "arm_guard_enabled": bool(ctx["arm_guard_enabled"]),
                "leg_guard_enabled": bool(ctx["leg_guard_enabled"]),
                "root_state_w": d.root_state_w.detach().cpu().numpy().astype(np.float64).tolist(),
                "q18": d.joint_pos[:, env.joint_ids].detach().cpu().numpy().astype(np.float64).tolist(),
                "qd18": d.joint_vel[:, env.joint_ids].detach().cpu().numpy().astype(np.float64).tolist(),
                "traj_ids": t_tid_all.astype(int).tolist(),
                "target_active": t_act_all.astype(bool).tolist(),
                "target_pos": t_pos_all.astype(np.float64).tolist(),
                "target_times_s": t_times_all.astype(np.float64).tolist(),
                "target_zone_id": t_zid_all.astype(int).tolist(),
                "post_jump_types": pj_types,
                "init_plan_sha256": plan_digest,
            }
        return None

    arm_init_records: dict[str, dict[str, Any]] = {}

    def hooked_reset_idx(env_ids: torch.Tensor) -> None:
        ids_list = [int(x) for x in env_ids.detach().cpu().tolist()]
        if ctx["in_explicit_arm_reset"]:
            orig_reset_idx(env_ids)
            init_snap = _capture_post_reset_episode_init(ids_list, start_tick=0)
            if init_snap is not None:
                arm_init_records[ctx["arm"]] = init_snap
            return

        if ctx["reset_called_in_tick"]:
            err = {"code": "ERR_DOUBLE_RESET_IN_SINGLE_TICK", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"])}
            ctx["safety_error"] = err
            raise T06AbortError(err)
        ctx["reset_called_in_tick"] = True
        ctx["reset_ids_seen"] = list(ids_list)

        expected_reset_ids = torch.where(ctx["native_term"] | ctx["native_trunc"])[0].cpu().tolist()
        if len(ids_list) != len(set(ids_list)) or sorted(ids_list) != sorted(expected_reset_ids):
            ctx["reset_id_diff_count"] += 1
            err = {"code": "ERR_RESET_ENV_IDS_MISMATCH", "arm": ctx["arm"], "local_tick": int(ctx["local_tick"]), "actual": ids_list, "expected": expected_reset_ids}
            ctx["safety_error"] = err
            raise T06AbortError(err)

        ledger: ta.ShotAndEpisodeLedger = ctx["ledger"]
        pre = ctx["pre_dones"]
        dec = ctx["decoded"]
        diag_c = ctx["post_rewards_diag"]
        bms_c = ctx["post_rewards_bms_s"]

        for e in ids_list:
            ctx["event_counter"] += 1
            ep_id = ledger.episode_id[e]
            arm_name = ctx["arm"]
            ev_id = f"{args.job}-{arm_name}-E{ctx['event_counter']:04d}-env{e}-ep{ep_id}-t{int(ctx['local_tick'])}"
            t_now = bool(ctx["native_term"][e].item())
            tr_now = bool(ctx["native_trunc"][e].item())
            bmask = int(dec["bitmask"][e].item())
            active_bits = ta.bitmask_to_names(bmask)

            prefix_obj = ring.export_env_prefix(e, suite="S3", part_names=part_names)
            exported_prefixes[ev_id] = prefix_obj
            first_cause = ta.determine_first_cause_from_prefix(active_bits, prefix_obj["frames"])

            s_idx = int(pre["slot_idx"][e].item())
            ep_tick = int(pre["episode_length_buf"][e].item())
            tth = float(pre["sched_cur"]["time_to_hit"][e].item())
            h_now = bool(pre["sched_cur"]["hit_now"][e].item())
            t_act = bool(pre["sched_cur"]["target_active"][e].item())
            prev_hit = bool(pre["hit_fired"][e, s_idx - 1].item()) if s_idx > 0 else False
            b_spd = float(pre["base_lin_vel_w"][e, :2].norm().item())
            phase_lbl = ta.classify_phase(
                time_to_hit_s=tth, hit_now=h_now, target_active=t_act, slot_idx=s_idx, prev_slot_hit_fired=prev_hit, base_speed_mps=b_spd
            )
            ep_meta = ledger.episode_meta.get(("S3", e, ep_id), {})
            shot_meta = ledger.shots.get(("S3", e, ep_id, s_idx), {})
            p_last = sub_state["part_force_last"][e].detach().cpu().tolist()
            parts_gt_1n = [part_names[i] for i, v in enumerate(p_last) if v > 1.0]

            ev_record = {
                "event_id": ev_id,
                "run_id": args.job,
                "arm": arm_name,
                "arm_guard_enabled": bool(ctx["arm_guard_enabled"]),
                "leg_guard_enabled": bool(ctx["leg_guard_enabled"]),
                "suite": "S3",
                "env_id": e,
                "old_episode_id": ep_id,
                "new_episode_id": ep_id + 1,
                "local_tick": int(ctx["local_tick"]),
                "global_common_step": int(env.common_step_counter),
                "episode_tick": ep_tick,
                "sim_substep_end": int(env._sim_step_counter),
                "action_seq": int(ctx["action_seq"]),
                "term_now": t_now,
                "trunc_now": tr_now,
                "bitmask": bmask,
                "active_bits": active_bits,
                "first_cause": first_cause,
                "raw_values": {
                    "body_force_n": float(dec["raw_values"]["body_force_n"][e].item()),
                    "body_force_substep_max_n": float(sub_state["body_force_max"][e].item()),
                    "root_z_m": float(dec["raw_values"]["root_z_m"][e].item()),
                    "roll_deg": float(dec["raw_values"]["roll_deg"][e].item()),
                    "pitch_deg": float(dec["raw_values"]["pitch_deg"][e].item()),
                    "yaw_deg": float(dec["raw_values"]["yaw_deg"][e].item()),
                    "episode_length": ep_tick,
                },
                "contacting_parts_gt_1n": parts_gt_1n,
                "slot_idx": s_idx,
                "slot_idx_1based": s_idx + 1,
                "time_to_hit_s": tth,
                "same_tick_hit_mask": bool(diag_c["hit_mask"][e].item()),
                "phase_label": phase_lbl,
                "post_jump_type": ep_meta.get("init_meta", {}).get("post_jump_type", "unknown"),
                "base_speed_mps": b_spd,
                "yaw_abs_deg": abs(float(dec["raw_values"]["yaw_deg"][e].item())),
                "step_displacement_m": shot_meta.get("step_displacement_m"),
                "displacement_bucket": shot_meta.get("displacement_bucket", "unknown"),
                "direction_reversal": shot_meta.get("direction_reversal", "unknown"),
                "bms_sum12_tau_nm": float(pre["sum12_tau_nm"][e].item()),
                "bms_cont_surge_s": float(bms_c[e].item()),
                "arm_current_abs_a": float(pre["arm_current_abs_a"][e].item()),
                "arm_current_pos_power_a": float(pre["arm_current_pos_power_a"][e].item()),
            }
            ledger.record_reset_event(e, global_tick=int(ctx["local_tick"]), term_now=t_now, trunc_now=tr_now, event_record=ev_record)
            term_events_fh.write(ta.dumps_strict_json(ev_record) + "\n")
        term_events_fh.flush()

        orig_reset_idx(env_ids)
        for e in ids_list:
            ledger.advance_episode_id(e)
        ring.reset_envs(env_ids)
        _capture_post_reset_episode_init(ids_list, start_tick=int(ctx["local_tick"]))

    env._pre_physics_step = hooked_pre_physics_step
    env._apply_action = hooked_apply_action
    env.scene.write_data_to_sim = hooked_write_data_to_sim
    env.scene.update = hooked_scene_update
    env._get_dones = hooked_get_dones
    env._get_rewards = hooked_get_rewards
    env._reset_idx = hooked_reset_idx

    # 6) Execute paired arms: baseline (arm guard ON, leg guard OFF) -> projected (arm guard ON, leg guard ON)
    arm_configs = {
        "baseline": {"arm_guard_enabled": True, "leg_guard_enabled": False, "description": "v2_arm_velocity_box_only_native_legs"},
        "projected": {"arm_guard_enabled": True, "leg_guard_enabled": True, "description": "v2_arm_velocity_box_plus_leg_paired_ray"},
    }
    arm_ledgers: dict[str, ta.ShotAndEpisodeLedger] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    arm_causes: dict[str, dict[str, Any]] = {}
    arm_clocks: dict[str, dict[str, Any]] = {}
    pair_alignment: dict[str, Any] | None = None

    expected_start_common = 0
    expected_start_sim = 0
    total_completed_ticks = 0
    aborted_reason: dict[str, Any] | None = None

    for arm_name in args.arms:
        if aborted_reason is not None:
            break

        start_common = int(env.common_step_counter)
        start_sim = int(env._sim_step_counter)
        if start_common != expected_start_common or start_sim != expected_start_sim:
            ctx["clock_diff_count"] += 1
            aborted_reason = {
                "code": "ERR_ARM_BOUNDARY_CLOCK_DISCONTINUITY",
                "arm": arm_name,
                "start_common": start_common,
                "expected_start_common": expected_start_common,
                "start_sim": start_sim,
                "expected_start_sim": expected_start_sim,
            }
            break

        ledger = ta.ShotAndEpisodeLedger(n, num_slots=int(env.eth_cfg.targets.num_targets_per_episode), suite="S3")
        ring.reset_all()
        ctx["arm"] = arm_name
        ctx["arm_guard_enabled"] = arm_configs[arm_name]["arm_guard_enabled"]
        ctx["leg_guard_enabled"] = arm_configs[arm_name]["leg_guard_enabled"]
        ctx["ledger"] = ledger
        ctx["buf"] = arm_bufs[arm_name]
        ctx["local_tick"] = 0
        ctx["action_seq"] = 0
        ctx["stable_controls"] = []
        ctx["safety_error"] = None
        sub_state["active"] = False

        torch.manual_seed(int(args.pair_seed))
        np.random.seed(int(args.pair_seed))
        env.eth_cfg.targets.post_jump_reset_prob = float(args.post_jump_reset_prob)

        ctx["in_explicit_arm_reset"] = True
        obs_dict, _ = env.reset()
        ctx["in_explicit_arm_reset"] = False
        obs = obs_dict["policy"]

        if int(env._sim_step_counter) != start_sim or int(env.common_step_counter) != start_common:
            ctx["clock_diff_count"] += 1
            aborted_reason = {"code": "ERR_RESET_ADVANCED_CLOCK", "arm": arm_name}
            break

        with torch.no_grad():
            first_act = actor.mean_action(obs)
        arm_init_records[arm_name]["first_obs"] = obs.detach().cpu().numpy().astype(np.float64).tolist()
        arm_init_records[arm_name]["first_action"] = first_act.detach().cpu().numpy().astype(np.float64).tolist()

        if arm_name == "projected":
            try:
                pair_alignment = verify_initial_pair_alignment(arm_init_records["baseline"], arm_init_records["projected"], tol=1e-5)
            except Exception as exc:
                aborted_reason = {"code": "ERR_INITIAL_PAIR_ALIGNMENT_FAILED", "detail": str(exc)}
                break

        prev_sim_counter = start_sim
        prev_common_step = start_common
        arm_completed_ticks = 0
        t_arm_start = time.perf_counter()

        with torch.no_grad():
            for step in range(1, n_ticks + 1):
                ctx["local_tick"] = step
                ctx["reset_called_in_tick"] = False
                ctx["reset_ids_seen"] = []
                ctx["safety_error"] = None

                act = first_act if step == 1 else actor.mean_action(obs)
                if act.shape != (n, ACT_DIM) or not bool(torch.isfinite(act).all().item()):
                    aborted_reason = {"code": "ERR_NONFINITE_OR_BAD_ACTION", "arm": arm_name, "local_tick": step}
                    break

                issued = act.detach().clone()
                try:
                    obs_dict, _rew, term_ret, trunc_ret, _extras = env.step(act)
                except T06AbortError as exc:
                    sub_state["active"] = False
                    aborted_reason = exc.reason
                    break
                obs = obs_dict["policy"]

                if not ta.action_aligned(step, ctx["action_seq"], issued, ctx["raw_actions"]):
                    ctx["action_diff_count"] += 1
                    aborted_reason = {"code": "ERR_ACTION_HANDOFF", "arm": arm_name, "local_tick": step}
                    break

                cur_sim_counter = int(env._sim_step_counter)
                cur_common_step = int(env.common_step_counter)
                if (
                    cur_sim_counter != prev_sim_counter + decim
                    or cur_common_step != prev_common_step + 1
                    or int(sub_state["substep_count"]) != decim
                    or int(sub_state["apply_calls_in_tick"]) != decim
                    or int(sub_state["write_calls_in_tick"]) != decim
                    or not bool(sub_state["substep_dt_ok"])
                ):
                    ctx["clock_diff_count"] += 1
                    aborted_reason = {
                        "code": "ERR_CLOCK_OR_SUBSTEP_MISMATCH",
                        "arm": arm_name,
                        "local_tick": step,
                        "sim_delta": cur_sim_counter - prev_sim_counter,
                        "substep_count": int(sub_state["substep_count"]),
                        "apply_calls": int(sub_state["apply_calls_in_tick"]),
                        "write_calls": int(sub_state["write_calls_in_tick"]),
                        "common_delta": cur_common_step - prev_common_step,
                    }
                    break
                prev_sim_counter = cur_sim_counter
                prev_common_step = cur_common_step

                if not bool((term_ret == ctx["native_term"]).all().item()) or not bool((trunc_ret == ctx["native_trunc"]).all().item()):
                    ctx["bitmap_diff_count"] += 1
                    aborted_reason = {"code": "ERR_STEP_RETURN_MISMATCH", "arm": arm_name, "local_tick": step}
                    break

                reset_mask = term_ret | trunc_ret
                expected_reset = torch.where(reset_mask)[0].cpu().tolist()
                if sorted(ctx["reset_ids_seen"]) != sorted(expected_reset):
                    ctx["reset_id_diff_count"] += 1
                    aborted_reason = {"code": "ERR_RESET_TRIGGER_MISMATCH", "arm": arm_name, "local_tick": step}
                    break

                pre_ep_len_t = ctx["pre_dones"]["episode_length_buf"]
                ep_len_ok = torch.where(reset_mask, env.episode_length_buf == 0, env.episode_length_buf == pre_ep_len_t)
                if not bool(ep_len_ok.all().item()):
                    ctx["generation_diff_count"] += 1
                    aborted_reason = {"code": "ERR_POST_RESET_EP_LEN_MISMATCH", "arm": arm_name, "local_tick": step}
                    break

                s0 = (step - 1) * decim
                s1 = s0 + decim
                buf = arm_bufs[arm_name]
                diag_c = ctx["post_rewards_diag"]
                hit_raw = diag_c["hit_mask"]
                tick_row = {
                    "arm": arm_name,
                    "arm_guard_enabled": bool(ctx["arm_guard_enabled"]),
                    "leg_guard_enabled": bool(ctx["leg_guard_enabled"]),
                    "suite": "S3",
                    "local_tick": step,
                    "global_common_step": cur_common_step,
                    "sim_substep_end": cur_sim_counter,
                    "action_seq": int(ctx["action_seq"]),
                    "term_env_ids": torch.where(term_ret)[0].cpu().tolist(),
                    "trunc_env_ids": torch.where(trunc_ret)[0].cpu().tolist(),
                    "reset_env_ids": expected_reset,
                    "hit_raw_env_ids": torch.where(hit_raw)[0].cpu().tolist(),
                    "hit_and_term_env_ids": torch.where(hit_raw & term_ret)[0].cpu().tolist(),
                    "arm_power_limited_substeps": int(buf["power_limited"][s0:s1].sum()),
                    "leg_power_limited_substeps": int(buf["leg_power_limited"][s0:s1].sum()),
                    "envelope_exceeded_substeps": int(buf["envelope_exceeded_any"][s0:s1].sum()),
                    "min_arm_alpha": float(buf["alpha"][s0:s1].min()),
                    "min_leg_alpha": float(buf["leg_alpha"][s0:s1].min()),
                    "max_arm_B_send_f32_a": float(buf["B_send_f32_a"][s0:s1].max()),
                    "max_leg_B_send_f32_a": float(buf["leg_B_send_f32_a"][s0:s1].max()),
                    "max_sum12_tau_1khz_nm": float(buf["leg_sum12_tau_nm"][s0:s1].max()),
                    "max_leg_curr_1khz_abs_a": float(np.abs(buf["leg_current_signed_a"][s0:s1]).max()),
                }
                ticks_fh.write(ta.dumps_strict_json(tick_row) + "\n")

                arm_completed_ticks = step
                total_completed_ticks += 1

        final_elapsed_s = (env.episode_length_buf.float() * env.step_dt).detach().cpu().tolist()
        ledger.finalize_window_end(arm_completed_ticks, per_env_final_elapsed_s=final_elapsed_s)

        for srec in sorted(ledger.shots.values(), key=lambda x: (x["env_id"], x["episode_id"], x["slot_idx"])):
            shots_fh.write(ta.dumps_strict_json({
                "arm": arm_name,
                "arm_guard_enabled": bool(ctx["arm_guard_enabled"]),
                "leg_guard_enabled": bool(ctx["leg_guard_enabled"]),
                **srec,
            }) + "\n")
        shots_fh.flush()
        ticks_fh.flush()

        arm_ledgers[arm_name] = ledger
        s_env_ticks = arm_completed_ticks * n
        s_sum = ledger.summarize(s_env_ticks)
        s_sum["arm_guard_enabled"] = bool(ctx["arm_guard_enabled"])
        s_sum["leg_guard_enabled"] = bool(ctx["leg_guard_enabled"])
        arm_summaries[arm_name] = s_sum
        arm_causes[arm_name] = ta.summarize_causes(
            ledger.events, exported_prefixes, ctx["stable_controls"], exposure_table=s_sum["exposure_at_risk_slots"]
        )
        arm_clocks[arm_name] = {
            "arm": arm_name,
            "arm_guard_enabled": bool(ctx["arm_guard_enabled"]),
            "leg_guard_enabled": bool(ctx["leg_guard_enabled"]),
            "description": arm_configs[arm_name]["description"],
            "pair_seed": int(args.pair_seed),
            "post_jump_reset_prob": float(args.post_jump_reset_prob),
            "target_ticks": n_ticks,
            "completed_ticks": arm_completed_ticks,
            "env_control_ticks": s_env_ticks,
            "vector_substeps": arm_completed_ticks * decim,
            "env_substeps": s_env_ticks * decim,
            "start_common_step": start_common,
            "end_common_step": int(env.common_step_counter),
            "start_sim_substep": start_sim,
            "end_sim_substep": int(env._sim_step_counter),
            "wall_time_s": round(time.perf_counter() - t_arm_start, 3),
        }
        expected_start_common = start_common + n_ticks
        expected_start_sim = start_sim + n_ticks * decim

    for fh in (term_events_fh, ticks_fh, shots_fh):
        fh.flush()
        os.fsync(fh.fileno())
        fh.close()

    # 7) Independent 1 kHz arm + leg (pre-vel, post-vel, 100 Hz ctrl-frame), envelope, BMS & kinematics summaries!
    arm_power_reports: dict[str, dict[str, Any]] = {}
    leg_power_reports: dict[str, dict[str, Any]] = {}
    arm_envelope_reports: dict[str, dict[str, Any]] = {}
    arm_leg_reports: dict[str, dict[str, Any]] = {}
    arm_kinematics_reports: dict[str, dict[str, Any]] = {}
    leg_kinematics_reports: dict[str, dict[str, Any]] = {}

    for arm_name in args.arms:
        if arm_name not in arm_clocks or arm_clocks[arm_name]["completed_ticks"] == 0:
            continue
        b = arm_bufs[arm_name]
        used_sub = arm_clocks[arm_name]["vector_substeps"]
        used_t = arm_clocks[arm_name]["completed_ticks"]
        ep_s = b["episode_id"][:used_sub]
        ph_s = b["phase_code"][:used_sub]
        hm_s = b["hit_mask_substep"][:used_sub]
        lt_s = b["local_tick"][:used_sub]
        sit_s = b["substep_in_tick"][:used_sub]
        ctrl_slice = slice(decim - 1, used_sub, decim)

        # Arm 6-axis power reports
        tau_a = b["tau_applied_arm"][:used_sub]
        qdp_a = b["qd_pre_arm"][:used_sub]
        qdq_a = b["qd_post_arm"][:used_sub]
        arm_power_reports[arm_name] = {
            "arm_guard_enabled": True,
            "primary_1khz_write_applied_with_qd_pre": summarize_arm_series_2d(
                tau_a, qdp_a, ep_s, ph_s, hm_s, dt_ms=1.0, local_tick_t=lt_s, substep_in_tick_t=sit_s
            ),
            "cross_1khz_write_applied_with_qd_post": summarize_arm_series_2d(
                tau_a, qdq_a, ep_s, ph_s, hm_s, dt_ms=1.0, local_tick_t=lt_s, substep_in_tick_t=sit_s
            ),
            "control_frame_100hz_10th_substep_qd_pre": summarize_arm_series_2d(
                tau_a[ctrl_slice], qdp_a[ctrl_slice], ep_s[ctrl_slice], ph_s[ctrl_slice], hm_s[ctrl_slice],
                dt_ms=10.0, local_tick_t=lt_s[ctrl_slice], substep_in_tick_t=sit_s[ctrl_slice],
            ),
            "control_frame_100hz_10th_substep_qd_post": summarize_arm_series_2d(
                tau_a[ctrl_slice], qdq_a[ctrl_slice], ep_s[ctrl_slice], ph_s[ctrl_slice], hm_s[ctrl_slice],
                dt_ms=10.0, local_tick_t=lt_s[ctrl_slice], substep_in_tick_t=sit_s[ctrl_slice],
            ),
        }
        arm_envelope_reports[arm_name] = summarize_envelope_coverage(
            qdq_a, b["U_env_arm"][:used_sub], b["B_req_a"][:used_sub],
            b["B_send_f32_a"][:used_sub], b["B_send_f64_a"][:used_sub],
            ep_s, lt_s, sit_s, arm_guard_enabled=True,
        )

        # Leg 12-axis power reports (write qd_pre, post qd_post, 100 Hz ctrl-frame)
        tau_l = b["tau_applied_leg"][:used_sub]
        qdp_l = b["qd_pre_leg"][:used_sub]
        qdq_l = b["qd_post_leg"][:used_sub]
        sig_lp, abs_lp, cons_lp, _, _, _ = compute_leg_currents_three_ways(tau_l, qdp_l)
        sig_lq, abs_lq, cons_lq, _, _, _ = compute_leg_currents_three_ways(tau_l, qdq_l)
        leg_power_reports[arm_name] = {
            "leg_guard_enabled": bool(arm_configs[arm_name]["leg_guard_enabled"]),
            "B_req_peak_a": float(np.max(b["leg_B_req_a"][:used_sub])),
            "B_send_f32_peak_a": float(np.max(b["leg_B_send_f32_a"][:used_sub])),
            "B_send_f64_peak_a": float(np.max(b["leg_B_send_f64_a"][:used_sub])),
            "primary_1khz_write_applied_with_qd_pre": summarize_leg_series_2d(
                tau_l, qdp_l, ep_s, ph_s, hm_s, dt_ms=1.0, local_tick_t=lt_s, substep_in_tick_t=sit_s
            ),
            "cross_1khz_write_applied_with_qd_post": summarize_leg_series_2d(
                tau_l, qdq_l, ep_s, ph_s, hm_s, dt_ms=1.0, local_tick_t=lt_s, substep_in_tick_t=sit_s
            ),
            "control_frame_100hz_10th_substep_qd_pre": summarize_leg_series_2d(
                tau_l[ctrl_slice], qdp_l[ctrl_slice], ep_s[ctrl_slice], ph_s[ctrl_slice], hm_s[ctrl_slice],
                dt_ms=10.0, local_tick_t=lt_s[ctrl_slice], substep_in_tick_t=sit_s[ctrl_slice],
            ),
            "control_frame_100hz_10th_substep_qd_post": summarize_leg_series_2d(
                tau_l[ctrl_slice], qdq_l[ctrl_slice], ep_s[ctrl_slice], ph_s[ctrl_slice], hm_s[ctrl_slice],
                dt_ms=10.0, local_tick_t=lt_s[ctrl_slice], substep_in_tick_t=sit_s[ctrl_slice],
            ),
            "pre_vs_post_diff": {
                "max_abs_qd_step_change_rad_s": float(np.max(np.abs(qdq_l - qdp_l))),
                "max_abs_post_minus_pre_a": float(np.max(abs_lq - abs_lp)),
                "max_cons_post_minus_pre_a": float(np.max(cons_lq - cons_lp)),
                "max_abs_signed_post_minus_pre_a": float(np.max(np.abs(sig_lq - sig_lp))),
            },
        }
        arm_leg_reports[arm_name] = summarize_leg_bms_1khz(
            b["leg_sum12_tau_nm"][:used_sub],
            b["leg_current_signed_a"][:used_sub],
            b["leg_current_cons_a"][:used_sub],
            ep_s,
            dt_ms=1.0,
        )

        # Arm & leg kinematics reports
        same_ep = ep_s[1:] == ep_s[:-1]
        q_sa, q_ra = b["q_send_arm"][:used_sub], b["q_request_arm"][:used_sub]
        adj_a = np.abs(q_sa[1:] - q_sa[:-1])[same_ep]
        act_diff_a = np.abs(b["act18_fb_arm"][:used_t] - b["act18_orig_arm"][:used_t])
        arm_kinematics_reports[arm_name] = {
            "arm_guard_enabled": True,
            "power_limited_substeps": int(b["power_limited"][:used_sub].sum()),
            "power_limited_fraction": float(b["power_limited"][:used_sub].mean()),
            "min_alpha": float(b["alpha"][:used_sub].min()),
            "mean_alpha_when_limited": float(b["alpha"][:used_sub][b["power_limited"][:used_sub]].mean()) if bool(b["power_limited"][:used_sub].any()) else None,
            "max_abs_q_send_minus_q_req_rad": float(np.max(np.abs(q_sa - q_ra))),
            "max_adjacent_q_send_rate_rad_s": float(adj_a.max() / float(args.physics_dt)) if adj_a.size else 0.0,
            "act18_feedback_changed_axes_count": int(b["act18_fb_changed"][:used_t].sum()),
            "act18_feedback_max_abs_diff": float(act_diff_a.max()) if act_diff_a.size else 0.0,
        }

        q_sl, q_rl = b["q_send_leg"][:used_sub], b["q_request_leg"][:used_sub]
        adj_l = np.abs(q_sl[1:] - q_sl[:-1])[same_ep]
        act_diff_l = np.abs(b["act18_fb_leg"][:used_t] - b["act18_orig_leg"][:used_t])
        leg_kinematics_reports[arm_name] = {
            "leg_guard_enabled": bool(arm_configs[arm_name]["leg_guard_enabled"]),
            "leg_power_limited_substeps": int(b["leg_power_limited"][:used_sub].sum()),
            "leg_power_limited_fraction": float(b["leg_power_limited"][:used_sub].mean()),
            "min_leg_alpha": float(b["leg_alpha"][:used_sub].min()),
            "mean_leg_alpha_when_limited": float(b["leg_alpha"][:used_sub][b["leg_power_limited"][:used_sub]].mean()) if bool(b["leg_power_limited"][:used_sub].any()) else None,
            "intentional_leg_delta_max_abs_rad": float(np.max(np.abs(q_sl - q_rl))),
            "max_adjacent_q_send_leg_rate_rad_s": float(adj_l.max() / float(args.physics_dt)) if adj_l.size else 0.0,
            "act18_leg_feedback_changed_axes_count": int(b["act18_fb_leg_changed"][:used_t].sum()),
            "act18_leg_feedback_max_abs_diff": float(act_diff_l.max()) if act_diff_l.size else 0.0,
        }

    # 8) Export substeps.npz (pure numeric / fixed-width unicode arrays, NO object arrays!)
    substeps_path = out_dir / "substeps.npz"
    if substeps_path.exists():
        raise FileExistsError(f"Refusing to overwrite {substeps_path}")
    npz_payload: dict[str, Any] = {
        "arm_joint_names": np.array(list(arm_guard.JOINTS), dtype="<U16"),
        "leg_joint_names": np.array(list(LEG_JOINTS_12), dtype="<U16"),
        "phase_code_names": np.array(list(PHASE_NAMES), dtype="<U32"),
        "arm_motor_constants_nm_per_a": np.asarray(ARM_KM_F64, dtype=np.float32),
        "arm_effort_limits_nm": np.asarray(ARM_EFFORT_F64, dtype=np.float32),
        "arm_speed_limits_rad_s": np.asarray(ARM_SPEED_F64, dtype=np.float32),
        "arm_bus_voltage_v": np.float32(ARM_VBUS_F64),
        "arm_kp": np.float32(ARM_KP_F64),
        "arm_kd": np.float32(ARM_KD_F64),
        "vbox_rad_s": VBOX_RAD_S,
        "leg_motor_constant_nm_per_a": np.float32(LEG_KM_NM_PER_A),
        "leg_effort_limits_nm": LEG_EFFORT_F32,
        "leg_speed_limits_rad_s": np.asarray(LEG_SPEED_F64, dtype=np.float32),
        "leg_bus_voltage_v": np.float32(LEG_BUS_VOLTAGE_V),
        "leg_kp": np.float32(LEG_KP_F64),
        "leg_kd": np.float32(LEG_KD_F64),
        "default_q18_rad": default_q18_f32,
        "limits18_rad": limits18_f32,
        "q_min_leg_rad": q_min_leg_f32,
        "q_max_leg_rad": q_max_leg_f32,
        "q_min_arm_rad": q_min_arm_f32,
        "q_max_arm_rad": q_max_arm_f32,
    }
    for arm_name in args.arms:
        for k, arr in arm_bufs[arm_name].items():
            npz_payload[f"{arm_name}__{k}"] = arr
    with open(substeps_path, "xb") as npz_fh:
        np.savez(npz_fh, **npz_payload)
        npz_fh.flush()
        os.fsync(npz_fh.fileno())

    # 9) Export pairs.json, event_prefixes.json, causes.json, input_sha256.json
    def _first_cause_map(arm_name: str) -> dict[int, str]:
        out_m: dict[int, str] = {}
        if arm_name in arm_ledgers:
            for ev in arm_ledgers[arm_name].events:
                if ev.get("term_now") and int(ev["env_id"]) not in out_m:
                    out_m[int(ev["env_id"])] = str(ev.get("first_cause", {}).get("first_cause_combo", "UNKNOWN"))
        return out_m

    pair_comp = (
        build_pair_comparison(
            n,
            int(env.eth_cfg.targets.num_targets_per_episode),
            arm_ledgers["baseline"].shots,
            arm_ledgers["projected"].shots,
            arm_ledgers["baseline"].per_env_first_term_tick,
            arm_ledgers["projected"].per_env_first_term_tick,
            dict(ctx["ep0_leg_lim_by_env_slot"]),
            proj_ep0_arm_limited_by_env_slot=dict(ctx["ep0_arm_lim_by_env_slot"]),
            base_first_cause_by_env=_first_cause_map("baseline"),
            proj_first_cause_by_env=_first_cause_map("projected"),
        )
        if ("baseline" in arm_ledgers and "projected" in arm_ledgers)
        else {"status": "INCOMPLETE_ARMS"}
    )

    pairs_path = out_dir / "pairs.json"
    _write_exclusive_text(
        pairs_path,
        ta.dumps_strict_json(
            {
                "schema": "eth-normal-hit-t06-v3-pairs-v1",
                "job_id": args.job,
                "arm_guard": args.guard,
                "leg_guard": args.leg_guard,
                "arm_configs": arm_configs,
                "pair_seed": int(args.pair_seed),
                "post_jump_reset_prob": float(args.post_jump_reset_prob),
                "initial_alignment": pair_alignment,
                "initial_snapshots": arm_init_records,
                "comparison": pair_comp,
            },
            indent=2,
        )
        + "\n",
    )

    prefixes_path = out_dir / "event_prefixes.json"
    _write_exclusive_text(
        prefixes_path,
        ta.dumps_strict_json(
            {
                "schema": "eth-normal-hit-t06-v3-prefixes-v1",
                "job_id": args.job,
                "ring_capacity_ticks": ta.RING_CAPACITY,
                "event_count": len(exported_prefixes),
                "events": exported_prefixes,
                "first_arm_trigger_prefixes": ctx["first_arm_trigger_prefix"],
                "first_leg_trigger_prefix": ctx["first_leg_trigger_prefix"],
            },
            indent=2,
        )
        + "\n",
    )

    causes_path = out_dir / "causes.json"
    _write_exclusive_text(
        causes_path,
        ta.dumps_strict_json(
            {"schema": "eth-normal-hit-t06-v3-causes-v1", "job_id": args.job, "arm_configs": arm_configs, "arms": arm_causes},
            indent=2,
        )
        + "\n",
    )

    inputs_after = verify_all_locked_t06_inputs(E_ROOT)
    inputs_unchanged = all(inputs_before[k]["sha256"] == inputs_after[k]["sha256"] for k in inputs_before)

    input_sha_path = out_dir / "input_sha256.json"
    _write_exclusive_text(
        input_sha_path,
        ta.dumps_strict_json(
            {
                "schema": "eth-normal-hit-t06-v3-inputs-v1",
                "job_id": args.job,
                "locked_count": len(inputs_after),
                "all_unchanged_before_and_after": inputs_unchanged,
                "manifest_sha256": recomputed_msha,
                "source_sha256": expected_src_hashes,
                "locked_inputs": {k: {"path": inputs_after[k]["path"], "sha256": inputs_after[k]["sha256"]} for k in inputs_after},
            },
            indent=2,
        )
        + "\n",
    )

    # 10) Evaluate all falsifiable criteria & build single-line strict result.json
    total_env_control_ticks = total_completed_ticks * n
    total_env_substeps = total_env_control_ticks * decim
    all_reconciled_zero = (
        ctx["clock_diff_count"] == 0
        and ctx["action_diff_count"] == 0
        and ctx["bitmap_diff_count"] == 0
        and ctx["generation_diff_count"] == 0
        and ctx["reset_id_diff_count"] == 0
        and ctx["substep_write_diff_count"] == 0
        and ctx["cross_channel_diff_count"] == 0
    )
    evidence_complete = (
        aborted_reason is None
        and total_completed_ticks == 2 * n_ticks
        and total_env_control_ticks == 2 * n_ticks * n
        and total_env_substeps == 2 * n_ticks * n * decim
        and set(arm_summaries.keys()) == {"baseline", "projected"}
        and pair_alignment is not None
        and pair_alignment.get("aligned") is True
        and all_reconciled_zero
        and inputs_unchanged
    )

    verdicts: dict[str, Any] = {}
    if evidence_complete:
        # Check arm criteria on BOTH baseline and projected (both have arm_guard_enabled=True!)
        for aname in ("baseline", "projected"):
            apre = arm_power_reports[aname]["primary_1khz_write_applied_with_qd_pre"]["total"]
            apost = arm_power_reports[aname]["cross_1khz_write_applied_with_qd_post"]["total"]
            aenv = arm_envelope_reports[aname]
            verdicts[f"{aname}_arm_B_le_8p0a"] = "PASS" if max(aenv["B_send_f32_peak_a"], aenv["B_send_f64_peak_a"]) <= 8.0 else "FAIL"
            verdicts[f"{aname}_arm_pre_cons_le_8p0a"] = "PASS" if apre["conservative"]["peak_a"] <= 8.0 else "FAIL"
            verdicts[f"{aname}_arm_pre_abs_le_8p5a"] = "PASS" if apre["absolute"]["peak_a"] <= 8.5 else "FAIL"
            verdicts[f"{aname}_arm_post_cons_le_8p5a"] = "PASS" if apost["conservative"]["peak_a"] <= 8.5 else "FAIL"
            verdicts[f"{aname}_arm_post_abs_le_8p5a"] = "PASS" if apost["absolute"]["peak_a"] <= 8.5 else "FAIL"
            verdicts[f"{aname}_arm_envelope_zero_exceeded"] = "PASS" if aenv["envelope_exceeded_substeps"] == 0 else "FAIL"

        # Candidate leg criteria (40 A pre-write B; 42 A pre/post absolute & conservative; BMS >225 Nm >30 ms)
        lp_pre = leg_power_reports["projected"]["primary_1khz_write_applied_with_qd_pre"]["total"]
        lp_post = leg_power_reports["projected"]["cross_1khz_write_applied_with_qd_post"]["total"]
        lp_meta = leg_power_reports["projected"]
        lp_bms = arm_leg_reports["projected"]
        verdicts["projected_leg_pre_write_B_le_40a"] = (
            "PASS" if max(lp_meta["B_send_f32_peak_a"], lp_meta["B_send_f64_peak_a"]) <= 40.0 else "FAIL"
        )
        verdicts["projected_leg_pre_write_abs_le_42a"] = "PASS" if lp_pre["absolute"]["peak_a"] <= 42.0 else "FAIL"
        verdicts["projected_leg_pre_write_cons_le_42a"] = "PASS" if lp_pre["conservative"]["peak_a"] <= 42.0 else "FAIL"
        verdicts["projected_leg_post_step_abs_le_42a"] = "PASS" if lp_post["absolute"]["peak_a"] <= 42.0 else "FAIL"
        verdicts["projected_leg_post_step_cons_le_42a"] = "PASS" if lp_post["conservative"]["peak_a"] <= 42.0 else "FAIL"
        verdicts["projected_leg_post_step_gt42a_ms_zero"] = (
            "PASS" if (lp_post["absolute"]["gt42_ms"] == 0.0 and lp_post["conservative"]["gt42_ms"] == 0.0) else "FAIL"
        )
        verdicts["projected_bms_strictly_gt_30ms_zero"] = "PASS" if lp_bms["envs_bms_strictly_gt_30ms"] == 0 else "FAIL"

        # Reliability & legal return non-regression vs baseline (same seed 203008, both with arm guard!)
        b_sum = arm_summaries["baseline"]
        p_sum = arm_summaries["projected"]
        b_hist = b_sum["shots_total"]["historical_legal_return_rate"]
        p_hist = p_sum["shots_total"]["historical_legal_return_rate"]
        b_fi = b_sum["shots_total"]["failure_inclusive_legal_return_rate"]
        p_fi = p_sum["shots_total"]["failure_inclusive_legal_return_rate"]
        verdicts["projected_stability_non_regression"] = "PASS" if p_sum["unique_term_envs"] <= b_sum["unique_term_envs"] else "FAIL"
        verdicts["projected_init6_non_regression"] = (
            "PASS"
            if p_sum["initial_episode_reset_free_6shot_complete_envs"] >= b_sum["initial_episode_reset_free_6shot_complete_envs"]
            else "FAIL"
        )
        verdicts["projected_hist_legal_non_regression"] = (
            "PASS" if (b_hist is not None and p_hist is not None and p_hist >= b_hist) else "FAIL"
        )
        verdicts["projected_fi_legal_non_regression"] = (
            "PASS" if (b_fi is not None and p_fi is not None and p_fi >= b_fi) else "FAIL"
        )
        verdicts["small_sample_not_training_or_deployment_approval"] = True

    artifact_paths = {
        "source_sha256": str(src_sha_path),
        "offline_tests_json": str(offline_path),
        "input_sha256_json": str(input_sha_path),
        "pairs_json": str(pairs_path),
        "substeps_npz": str(substeps_path),
        "ticks_jsonl": str(ticks_path),
        "shots_jsonl": str(shots_path),
        "term_events_jsonl": str(term_events_path),
        "event_prefixes_json": str(prefixes_path),
        "causes_json": str(causes_path),
        "result_json": str(out_dir / "result.json"),
    }
    artifact_sha256 = {
        k: verify_regular_single_link_sha256(Path(v))["sha256"]
        for k, v in artifact_paths.items()
        if k != "result_json" and Path(v).is_file()
    }

    wall_s = time.perf_counter() - t_wall_start
    result_payload = {
        "job_id": args.job,
        "mode": args.mode,
        "guard": args.guard,
        "leg_guard": args.leg_guard,
        "arm_configs": arm_configs,
        "status": "PASS" if evidence_complete else "ABORTED",
        "aborted_reason": aborted_reason,
        "wall_time_s": round(wall_s, 3),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "counts": {
            "num_envs": n,
            "arms": list(args.arms),
            "ticks_per_arm": n_ticks,
            "total_vector_ticks": total_completed_ticks,
            "total_env_control_ticks": total_env_control_ticks,
            "total_vector_substeps": total_completed_ticks * decim,
            "total_env_substeps": total_env_substeps,
            "reconciliation_diffs": {
                "clock_diff": int(ctx["clock_diff_count"]),
                "action_diff": int(ctx["action_diff_count"]),
                "bitmap_diff": int(ctx["bitmap_diff_count"]),
                "generation_diff": int(ctx["generation_diff_count"]),
                "reset_id_diff": int(ctx["reset_id_diff_count"]),
                "substep_write_diff": int(ctx["substep_write_diff_count"]),
                "cross_channel_diff": int(ctx["cross_channel_diff_count"]),
            },
        },
        "arm_clocks": arm_clocks,
        "pair_alignment": pair_alignment,
        "pair_comparison_summary": pair_comp.get("initial_episode_paired_counts") if isinstance(pair_comp, dict) else None,
        "pair_termination_shift": pair_comp.get("termination_shift") if isinstance(pair_comp, dict) else None,
        "arm_summaries": arm_summaries,
        "arm_power_reports": arm_power_reports,
        "arm_envelope_reports": arm_envelope_reports,
        "leg_power_reports": leg_power_reports,
        "arm_leg_reports": arm_leg_reports,
        "arm_kinematics_reports": arm_kinematics_reports,
        "leg_kinematics_reports": leg_kinematics_reports,
        "verdicts": verdicts,
        "disclaimers": [
            "BOTH arms (`baseline` and `projected`) run the identical v2 arm velocity-box guard (`arm_guard_enabled=True`); `baseline` is NOT an unguarded native arm baseline.",
            "Single-factor intervention is `leg_guard_enabled=False` (`baseline`) vs `True` (`projected`, 12-axis paired-ray 40 A plan / 42 A hard).",
            "Leg 40 A internal margin is an experimental pre-write parameter; post-integration velocity change can still exceed 42 A and is checked independently.",
            "8-env S3 paired audit (seed 203008) is within-seed diagnostic evidence only; NOT training or real-hardware deployment approval.",
        ],
        "inputs_verified_before_and_after": inputs_unchanged,
        "locked_input_count": len(inputs_after),
        "manifest_sha256": recomputed_msha,
        "offline_tests_summary": {
            "passed_count": offline_res.get("passed_count"),
            "total_count": offline_res.get("total_count"),
            "all_passed": offline_res.get("all_passed"),
        },
        "artifact_paths": artifact_paths,
        "artifact_sha256": artifact_sha256,
    }

    result_path = out_dir / "result.json"
    _write_exclusive_text(result_path, ta.dumps_strict_json(result_payload) + "\n")
    dir_fd = os.open(out_dir, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)

    exit_code = 0 if evidence_complete else 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


def main(argv: list[str] | None = None) -> int:
    args = parse_strict_t06_args(argv)
    return run_paired_audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
