"""QuadSmash (Unitree Go2 + AgileX PiPER + Racket) Sim-to-Real Verification Suite.

Provides pretrained weight discovery (no training), hardware deployment contract
mapping (Go2 SDK2 + PiPER S-V1.9-0), Sim-to-Real reality-gap stress testing in
Isaac Lab PhysX, tail-of-queue GPU guard, and headed Isaac Sim 6.0.1 RTX video
recording for the full Jump -> Swing -> Land & Recover cycle.
"""

__all__ = [
    "checkpoint_registry",
    "domain_gap",
    "gpu_queue_guard",
    "hardware_contract",
    "policy_runtime",
]
