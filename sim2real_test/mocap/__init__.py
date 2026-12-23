"""Real-time optical Motion Capture (Mocap) data-link & calibration package for Go2 + PiPER + Shuttlecock."""

from .mocap_datalink import (
    DEFAULT_MOCAP_UDP_PORT,
    LEGACY_INTERCEPT_UDP_PORT,
    MOCAP_SCHEMA_V1,
    BallSample,
    MocapCoordConfig,
    MocapFrameV1,
    MocapUdpPublisher,
    MocapUdpReceiver,
    MocapVelocityEstimator,
    RigidBodySample,
    build_mocap_packet,
    parse_mocap_packet,
    verify_racket_fk_consistency,
)

__all__ = [
    "DEFAULT_MOCAP_UDP_PORT",
    "LEGACY_INTERCEPT_UDP_PORT",
    "MOCAP_SCHEMA_V1",
    "BallSample",
    "MocapCoordConfig",
    "MocapFrameV1",
    "MocapUdpPublisher",
    "MocapUdpReceiver",
    "MocapVelocityEstimator",
    "RigidBodySample",
    "build_mocap_packet",
    "parse_mocap_packet",
    "verify_racket_fk_consistency",
]
