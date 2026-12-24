"""Hardware-Consistent Actuator Models for 21.470 kg Unitree Go2 + AgileX PiPER + R2.1 Racket."""
from .piper_pos_servo import (
    Go2BackEmfBmsConfig,
    Go2BackEmfBmsEnvelopeTorch,
    Go2LegActuatorConfig,
    Go2LegActuatorTorch,
    PiperPosServoConfig,
    PiperPosServoNumpy,
    PiperPosServoTorch,
    RacketWhipConfig,
)

__all__ = [
    "Go2BackEmfBmsConfig",
    "Go2BackEmfBmsEnvelopeTorch",
    "Go2LegActuatorConfig",
    "Go2LegActuatorTorch",
    "PiperPosServoConfig",
    "PiperPosServoNumpy",
    "PiperPosServoTorch",
    "RacketWhipConfig",
]
