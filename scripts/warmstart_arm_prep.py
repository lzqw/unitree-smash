#!/usr/bin/env python3
"""Pure-CPU Zero-Shock Identity Warm-Start for Legal Early Arm Preparation (e.g. arm_prep=0.58s).

Given any trained actor.approach checkpoint at arm_prep=0.25s:
- Preserves exact 0.25s arm outputs (target = current policy) on all active g25 ticks (weight=6.0)
- Gently zeroes out the previously unsupervised extra early ticks (g_new > 0.02 & g_old <= 0.01)
  so turning on arm_prep=0.58s produces ZERO cold-start jerk on Panel A or Panel B
- Strictly freezes base, recovery, normalizer, and approach leg head 0:12
- Writes a contract-valid metadata['policy_execution'] via supermimic_policy_execution_v1.contract().
"""
import argparse
import copy
from pathlib import Path
import sys
import zipfile
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from quadsmash.rl.supermimic_v1 import load_ppo_initialized_actor
from quadsmash.rl.supermimic_physical_loop_loading_v1 import APPROACH_NAMES
from quadsmash.rl.supermimic_policy_execution_v1 import POSTHIT, contract as make_pe_contract


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tapes', type=Path, nargs='+', required=True)
    p.add_argument('--old-arm-prep', type=float, default=0.25)
    p.add_argument('--new-arm-prep', type=float, default=0.58)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=4096)
    p.add_argument('--lr', type=float, default=2.5e-4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False,
                      mmap=zipfile.is_zipfile(args.checkpoint))
    src_path = Path(ckpt['metadata']['init_policy_checkpoint']['path'])
    actor, _ = load_ppo_initialized_actor(src_path, 'cpu')
    actor.load_state_dict(ckpt['actor'], strict=True)
    actor.eval()
    mod = actor.actor

    obs_chunks = []
    for tp in args.tapes:
        raw = torch.load(tp, map_location='cpu', weights_only=False)
        t = raw['tape'] if 'tape' in raw else raw
        ep0 = t['episode'] == 0
        pre = ep0 & (~t['had_contact']) & t['present']
        obs = t['observation'][pre].float()
        obs_chunks.append(obs)
    obs_all = torch.cat(obs_chunks, dim=0)

    with torch.no_grad():
        actor.configure_approach_gate(args.old_arm_prep)
        g_old = actor.approach_action_gate(obs_all)
        actor.configure_approach_gate(args.new_arm_prep)
        g_new = actor.approach_action_gate(obs_all)
        keep = (g_new[:, 12:18].amax(-1) > 0.02) | (g_old[:, 12:18].amax(-1) > 0.02)
        obs_all = obs_all[keep]
        g_old = g_old[keep]
        g_new = g_new[keep]
        b_norm = mod.normalizer(obs_all)
        old_app = mod.approach(b_norm) * mod.approach_scale  # [N, 18]
        # Effective arm residual target under g_new so g_new * tgt_app == g_old * old_app!
        # Where g_old > 0.02: exact match to g_old * old_app; where g_old <= 0.02: 0.0!
        tgt_eff_arm = g_old[:, 12:18] * old_app[:, 12:18]
        old_eff_leg = g_old[:, :12] * old_app[:, :12]
        is_old = g_old[:, 12:18].amax(-1) > 0.02
        w_frame = torch.where(is_old, 6.0, 1.8)

        pre_extra = (~is_old) & (g_new[:, 12:18].amax(-1) > 0.05)
        init_old_rms = float(((g_new[:, 12:18] * old_app[:, 12:18] - tgt_eff_arm)[is_old]).square().mean().sqrt())
        init_ex_rms = float((g_new[:, 12:18] * old_app[:, 12:18])[pre_extra].square().mean().sqrt())
        print(f'[WarmStart] N={len(obs_all)} (old_active={int(is_old.sum())}, new_early={int(pre_extra.sum())}) '
              f'| BEFORE: old_eff_rms={init_old_rms:.4f}, early_rms={init_ex_rms:.4f}', flush=True)

    base_ref = {k: v.detach().clone() for k, v in actor.state_dict().items() if k not in APPROACH_NAMES}
    for n, param in actor.named_parameters():
        param.requires_grad_(n in APPROACH_NAMES)
    trainable = [(n, param) for n, param in actor.named_parameters() if param.requires_grad]
    init_params = {n: param.detach().clone() for n, param in trainable}
    opt = torch.optim.Adam([param for _, param in trainable], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.08)

    N = len(obs_all)
    actor.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (min(args.batch_size, N),))
        opt.zero_grad(set_to_none=True)
        pred_app = mod.approach(b_norm[idx]) * mod.approach_scale
        pred_eff_arm = g_new[idx, 12:18] * pred_app[:, 12:18]
        err_arm = (pred_eff_arm - tgt_eff_arm[idx]).square().mean(-1)
        loss_arm = (err_arm * w_frame[idx]).sum() / w_frame[idx].sum()
        pred_eff_leg = g_new[idx, :12] * pred_app[:, :12]
        loss_leg = (pred_eff_leg - old_eff_leg[idx]).square().mean()
        loss_prox = sum((p - init_params[n]).square().mean() for n, p in trainable) / len(trainable)
        loss = loss_arm + 30.0 * loss_leg + 0.002 * loss_prox
        loss.backward()
        for n, param in trainable:
            if n in ('actor.approach.4.weight', 'actor.approach.4.bias') and param.grad is not None:
                param.grad[:12].zero_()
        torch.nn.utils.clip_grad_norm_([param for _, param in trainable], 2.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == args.steps:
            actor.eval()
            with torch.no_grad():
                p_all = mod.approach(b_norm) * mod.approach_scale
                p_arm = g_new[:, 12:18] * p_all[:, 12:18]
                o_rms = float((p_arm[is_old] - tgt_eff_arm[is_old]).square().mean().sqrt())
                e_rms = float(p_arm[pre_extra].square().mean().sqrt())
                l_rms = float((g_new[:, :12] * p_all[:, :12] - old_eff_leg).square().mean().sqrt())
                print(f'  step {step:3d}/{args.steps}: old_eff_rms={o_rms:.4f} early_rms={e_rms:.4f} leg_rms={l_rms:.5f}', flush=True)
            actor.train()

    actor.eval()
    for k, v in base_ref.items():
        if torch.is_tensor(v):
            assert torch.equal(v, actor.state_dict()[k]), f'Frozen param mutated: {k}'

    out_ckpt = {k: v for k, v in ckpt.items()
                if k in ('algorithm', 'adapter_schema', 'actor', 'metadata', 'config',
                         'actor_updates', 'world_updates', 'critic_updates')}
    out_ckpt['metadata'] = copy.deepcopy(ckpt['metadata'])
    out_ckpt['metadata']['policy_execution'] = make_pe_contract(POSTHIT, arm_preparation_seconds=float(args.new_arm_prep))
    out_ckpt['actor'] = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, args.output)
    print(f'[WarmStart] Saved contract-valid arm_prep={args.new_arm_prep:.2f}s ckpt -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
