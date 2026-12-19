# Unitree-Smash (`eth_normal_hit`) — Complete Phase 0 → Phase 3 Technical Summary & Video Archive

> **Platform**: Unitree Go2 EDU (12-DoF) + AgileX PiPER (6-DoF) + COTS QDD Whip Wrist (`RS-00/DM-J4310`, +1 DoF) + AXFORCE80 Badminton Racket  
> **Physics**: Real feather shuttlecock aerodynamics (`L = 4.1 m`, `k = 0.2439 m⁻¹`, `e = 0.584`, `α_t = 0.730`, finite effective collision mass `M_eff = 37 g`) across the full `12.6 m × 5.18 m` BWF singles court (`x ∈ [-4.80, +7.80] m`, net at `x = 1.50 m, z = 1.524 m`) in GPU Isaac Lab PhysX (`500 Hz` / `1 kHz` / `16 kHz`).

---

## 1. Stage-by-Stage Video Showcase

| Stage | Video File | Resolution / FPS / Duration | Highlights |
| :--- | :--- | :---: | :--- |
| **Stage 0A · Base Hardware Mount** | [stage0a_go2_piper_mount_demo.mp4](videos/stage0a_go2_piper_mount_demo.mp4) | `960×640 · 24 fps · 4.0 s` | Initial Go2 + PiPER + AXFORCE80 mechanical mount assembly |
| **Stage 0B · Dock + 6061 Box Mount** | [stage0b_go2_piper_with_dock_mount_demo.mp4](videos/stage0b_go2_piper_with_dock_mount_demo.mp4) | `960×640 · 24 fps · 4.0 s` | Calibrated `21.470 kg` assembly with Orin NX expansion dock & 6061 CNC electronics enclosure |
| **Phase 1 (L4.1) · Early Net-Front Dual-Dog** | [dual_dog_l4_rally_showcase.mp4](runs/next_l41/videos/dual_dog_l4_rally_showcase.mp4) | `1920×1080 · 50 fps · 25.9 s` | Legacy rigid 18-DoF dual-dog net-front rallies (`3.93 rad/s` distal wrist cap) with D2 MCTS |
| **Phase 2A · Dual-Skill Depth Game** | [eth_phase2_success_showcase_20261218.mp4](runs/phase2_depth_game/videos/eth_phase2_success_showcase_20261218.mp4) | `1280×720 · 30 fps · 26.0 s` | Ground normal hit (104D) + airborne jump-smash (794D) routing with `80 ms` PD ramp & real shuttle aerodynamics |
| **Phase 2B · Clean Highlights (Zero-Shuffle)** | [eth_clean_highlights_1080p_v2.mp4](runs/phase2_depth_game/videos/eth_clean_highlights_1080p_v2.mp4) | `1920×1080 · 50 fps · 14.3 s` | Natural footwork gait (micro-shuffle eliminated) + Sim2Real SysID overlay & calibrated `FactorizedMPhys` |
| **Phase 3-A · Rigid `A0` vs QDD Whip `A5`** | [stage_p3a_a0_vs_a5_qdd_whip.mp4](runs/phase3_deep_rally/videos/stage_p3a_a0_vs_a5_qdd_whip.mp4) | `1920×1080 · 50 fps · 7.0 s` | Side-by-side at `x = -2.50 m` (1× + 0.5× slow-mo): Red `A0` rigid (`4.84 m/s`, hits net) vs Gold `A5` QDD whip (`11.29 m/s`, clears net `2.82 m` → `5.48 m`) |
| **Phase 3-B · 19-DoF 5-Skill Full-Court** | [stage_p3b_5skill_fullcourt.mp4](runs/phase3_deep_rally/videos/stage_p3b_5skill_fullcourt.mp4) | `1920×1080 · 50 fps · 12.9 s` | `best_p3_backcourt.pt` executing 5/5 legal full-court skills: `back_clear` (`ee=3.8 cm, 12.8 m/s → 5.23 m`), `fast_drive` (`5.39 m`), `net_lift` (`6.38 m`), `drop_slice` (`3.26 m`), `overhead_smash` (`ee=4.2 cm, 5.35 m`) |
| **Phase 3-C · Full-Court Dual-Dog Rally** | [stage_p3c_dual_dog_backcourt_rally.mp4](runs/phase3_deep_rally/videos/stage_p3c_dual_dog_backcourt_rally.mp4) | `1920×1080 · 50 fps · 21.0 s` | Both 19-DoF QDD Whip dogs (`AZ_Gen4 D3 MCTS` vs `Ground_Only`) trading continuous 4–5 shot backcourt-to-backcourt rallies across 12.6 m (`land_x` up to `5.67 m`, `vn` up to `12.8 m/s`, `BMS ≤ 179 Nm`, zero falls) |

### Keyframe Previews
- Phase 3-A: ![P3-A Keyframe](runs/phase3_deep_rally/videos/kf_p3a.png)
- Phase 3-B: ![P3-B Keyframe](runs/phase3_deep_rally/videos/kf_p3b.png)
- Phase 3-C: ![P3-C Keyframe](runs/phase3_deep_rally/videos/kf_p3c.png)

---

## 2. Phase 3 Quantitative Milestones

### Stage P3-A: First-Principles Hardware & Linkage Architecture (`A0–A6`)
- **Asset**: [Go2_Piper_QDDWrist_v1.usda](phase3_deep_rally/assets/Go2_Piper_QDDWrist_v1.usda) (`21.775 kg`, 19 revolute joints, `racket_whip_joint` at grip butt `r_sweet = 0.555 m`, `24 rad/s`, `12 Nm` peak, strictly non-destructive sublayer over `Go2_Piper_measured_calibrated.usda`).
- **Physics Ledger**: [physics_ledger_a0_a6.json](runs/phase3_deep_rally/p3a_physics_ledger/physics_ledger_a0_a6.json) comparing `A0` (rigid PiPER), `A1` (handle offset), `A2` (AgileX NERO 7-DoF), `A3` (NERO 6-DoF), `A4` (passive spring), `A5` (PiPER + COTS QDD Whip Wrist), and `A6` (NERO + COTS QDD Whip Wrist).
- **1 kHz PhysX Verification** ([verify_report.json](runs/phase3_deep_rally/p3a_physx_verify/verify_report.json)): `A0 = 4.707 m/s` (fails net from `-3.5 m`) vs `A5 = 11.761 / 11.755 m/s` across 2 consecutive zero-reset swings (zero self-collision, `BMS ≤ 141 Nm`).

### Stage P3-B: 19-DoF 5-Skill Full-Court RL Policy
- **Champion Checkpoint**: [best_p3_backcourt.pt](runs/phase3_deep_rally/p3b_backcourt_whip_v7_s3/best_p3_backcourt.pt) (`114D` causal obs → `19D` leg+arm+whip residual + causal forehand whip feedforward prior [causal_whip_prior.py](phase3_deep_rally/causal_whip_prior.py)).
- **Deterministic 512-env Full-Court Evaluation (`x ∈ [-3.6, +1.05] m`, `1,533` shots)**:
  - **Overall Legal Return Rate**: **`76.1%`** (`falls = 1–3 / 512`, `BMS_pk = 173 Nm < 225 Nm`)
  - **Backcourt Clear**: **`85.2%`** (`mean land_x = 5.21 m`, `vn = 10.97–11.02 m/s`)
  - **Front Net Lift**: **`83.0%`** (`mean land_x = 5.74 m`)
  - **Fast Drive**: **`79.5%`** (`mean land_x = 5.30 m`)
  - **Overhead Smash**: **`60.7%`**
  - **Drop Slice**: **`56.9–61.3%`**

### Stage P3-C: Depth-3 AlphaZero Pro-Athlete League & Real PhysX Dual-Dog Arena
- **Calibrated Opportunity Model**: `FactorizedMPhysV5` Round 1 ([m_phys_v5.pt](runs/phase3_deep_rally/p3c_mphys_v5_r1/m_phys_v5.pt), Brier `0.1455`) → Dyna-PhysX Round 2 ([m_phys_v5.pt](runs/phase3_deep_rally/p3c_mphys_v5_r2/m_phys_v5.pt), Brier `0.1231`, NLL `0.3985` across 288 real PhysX rallies / 619 shots).
- **AlphaZero Dual-Tower League Checkpoints**: [az_net_gen4.pt](runs/phase3_deep_rally/p3c_az_league_v4/az_net_gen4.pt) (`16,800` rallies) & Dyna-R2 [az_net_latest.pt](runs/phase3_deep_rally/p3c_az_league_dyna_r2/az_net_latest.pt) (`23,520` cumulative rallies).
- **Real PhysX Dual-Dog Full-Court Matches (416 rallies / 879 shots)**:
  - `AZ_Gen4 vs Ground_Only`: **`35–29` (`54.7%` win rate)**, `7` continuous `≥4`-shot rallies, `P90 land_x = 5.89 m`, `vn = 11.68 m/s`
  - `AZ_Gen4 vs Pro_ClearDrop`: **`39–25` (`60.9%` win rate)**
  - `AZ_DynaR2 vs Ground_Only`: **`70.8%` overall / `75.2%` backcourt legal rate**, `6` continuous `≥4`-shot rallies
  - `AZ_DynaR2 vs AZ_Gen0`: **`35–29` (`54.7%` win rate)**

---

## 3. Repository Structure

- [phase3_deep_rally/](phase3_deep_rally/) — Stage P3-A/B/C code, USD builder, causal whip prior, 19-DoF trainer, Depth-3 AlphaZero + Pro-Athlete League, real PhysX dual-dog arena, and RTX video pipeline.
- [phase2_depth_game/](phase2_depth_game/) — Phase 2 dual-skill depth game, zero-shuffle gait polish, `FactorizedMPhys`, and 16 kHz handover verification.
- [sim2real_sysid_overlay/](sim2real_sysid_overlay/) — Sim-to-Real system identification overlay (`sim2real_sysid_overlay_v1.json`) and audits.
- [next_l41/](next_l41/) — Phase 1 L4.1 dual-dog transforms, D2 MCTS, and RTX showcase pipeline.
- [embodied_alphazero/](embodied_alphazero/) — Core Embodied AlphaZero dual-tower & stochastic MCTS modules.
- [tests/](tests/) — Complete CPU regression suite (**103/103 passing**).
