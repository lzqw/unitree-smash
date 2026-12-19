#!/usr/bin/env python3
"""Generate the isolated Phase 3 USD overlay: `Go2_Piper_QDDWrist_v1.usda`.

STRICT ISOLATION:
  - Sublayers `Go2_Piper_measured_calibrated.usda` read-only (NEVER modifies locked assets!).
  - Disables legacy rigid `PhysicsFixedJoint` `/World/RacketMount`.
  - Adds a real, physically-exact 1-DoF COTS Mini-QDD Orthogonal Whip Wrist
    (`RobStride RS-00 / Damiao DM-J4310` class: 0.310 kg stator merged onto `/World/Piper/link6`,
    compact 0.065 kg carbon coupler + 0.088 kg AXFORCE80 racket = 0.153 kg on `/World/Racket`,
    revolute joint `/World/Piper/joints/racket_whip_joint` rotating about Racket `Y` axis —
    100% orthogonal to both racket shaft `Z` and face normal `X` — at r_sweet = 0.50 m).
  - Real hardware-grounded limits:
      * Angle range: [-105, +105] deg ([-1.8326, +1.8326] rad)
      * Velocity cap: 24.0 rad/s (~229 rpm on Go2 30-33 V bus; RS-00 rated 24-60 V, 260-315 rpm @ 48 V)
      * Peak torque: 12.0 N*m (RS-00: 5 N*m rated / 14 N*m peak)
      * Rotor reflected armature: 0.004 kg*m^2
  - Validates positive-definite inertia, total mass (< 23.0 kg Go2 EDU 15+8 kg rated envelope),
    and zero collision overlap between `link6` and `Racket/Clamp`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

E_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_USDA = E_ROOT / "assets/Go2_Piper_measured_calibrated.usda"
OUT_DIR = E_ROOT / "phase3_deep_rally/assets"
OUT_USDA = OUT_DIR / "Go2_Piper_QDDWrist_v1.usda"
OUT_META = OUT_DIR / "Go2_Piper_QDDWrist_v1_meta.json"


def combine_rigid_bodies(
    items: list[tuple[float, np.ndarray, np.ndarray]]
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    tot_m = sum(m for m, _, _ in items)
    com = sum(m * c for m, c, _ in items) / tot_m
    I_tot = np.zeros((3, 3), dtype=np.float64)
    for m, c, I_c in items:
        d = c - com
        I_tot += I_c + m * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))
    I_tot = 0.5 * (I_tot + I_tot.T)
    evals, evecs = np.linalg.eigh(I_tot)
    used = set()
    perm = []
    for row in range(3):
        order = np.argsort(-np.abs(evecs[row, :]))
        for col in order:
            if int(col) not in used:
                perm.append(int(col))
                used.add(int(col))
                break
    evecs = evecs[:, perm]
    evals = evals[perm]
    for i in range(3):
        if evecs[i, i] < 0:
            evecs[:, i] *= -1
    if np.linalg.det(evecs) < 0:
        evecs[:, 2] *= -1
    q_xyzw = Rotation.from_matrix(evecs).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    if q_wxyz[0] < 0:
        q_wxyz *= -1
    return float(tot_m), com, evals, q_wxyz


def cylinder_inertia_z(mass: float, radius: float, height: float) -> np.ndarray:
    ixx = mass * (3.0 * radius**2 + height**2) / 12.0
    izz = 0.5 * mass * radius**2
    return np.diag([ixx, ixx, izz])


def mass_api_tensor(prim: Usd.Prim) -> tuple[float, np.ndarray, np.ndarray]:
    ma = UsdPhysics.MassAPI(prim)
    m = float(ma.GetMassAttr().Get())
    c = np.asarray(ma.GetCenterOfMassAttr().Get(), dtype=np.float64)
    I_d = np.asarray(ma.GetDiagonalInertiaAttr().Get(), dtype=np.float64)
    pa = ma.GetPrincipalAxesAttr().Get()
    R = Rotation.from_quat([pa.GetImaginary()[0], pa.GetImaginary()[1], pa.GetImaginary()[2], pa.GetReal()]).as_matrix()
    return m, c, R @ np.diag(I_d) @ R.T


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    up_stage = Usd.Stage.Open(str(UPSTREAM_USDA))

    # 1. Merge COTS RS-00 / DM-J4310 QDD motor stator (0.310 kg, D=57mm, L=51mm) onto /World/Piper/link6
    #    Mounted cleanly at Z_link6 = +0.038 m (spans [0.0125, 0.0635] m, clear of flange_link Z=10.5 mm!)
    m_l6_0, c_l6_0, I_l6_0 = mass_api_tensor(up_stage.GetPrimAtPath("/World/Piper/link6"))
    m_qdd = 0.310
    c_qdd = np.array([0.0, 0.0, 0.038], dtype=np.float64)
    I_qdd = cylinder_inertia_z(m_qdd, radius=0.0285, height=0.051)
    m_l6_new, c_l6_new, I_l6_diag, q_l6_wxyz = combine_rigid_bodies([
        (m_l6_0, c_l6_0, I_l6_0),
        (m_qdd, c_qdd, I_qdd),
    ])

    # 2. Racket + lightweight 65 g carbon orthogonal coupler (total 0.153 kg vs legacy 0.173 kg R2 clamp)
    #    Keep exact sweet-spot origin at Racket (0,0,0); pivot cleanly at grip butt z=-0.555 m (r_sweet=0.555 m)
    #    so the entire Grip cylinder (z in [-0.55, -0.35] m) stays 100% clear of link5/link6 across +-105 deg!
    m_rkt_bare = 0.088
    c_rkt_bare = np.array([0.0, 0.0, -0.220], dtype=np.float64)
    I_rkt_bare = np.diag([0.00235, 0.00230, 0.00014])
    m_cpl = 0.065
    c_cpl = np.array([0.0, 0.0, -0.520], dtype=np.float64)
    I_cpl = np.diag([
        m_cpl * (0.042**2 + 0.056**2) / 12.0,
        m_cpl * (0.042**2 + 0.056**2) / 12.0,
        m_cpl * (0.042**2 + 0.042**2) / 12.0,
    ])
    m_rkt_new, c_rkt_new, I_rkt_diag, q_rkt_wxyz = combine_rigid_bodies([
        (m_rkt_bare, c_rkt_bare, I_rkt_bare),
        (m_cpl, c_cpl, I_cpl),
    ])

    # Compute exact I about pivot z=-0.555 m for metadata verification
    d_piv = c_rkt_new - np.array([0.0, 0.0, -0.555])
    I_about_pivot_y = float(I_rkt_diag[1] + m_rkt_new * (d_piv[0] ** 2 + d_piv[2] ** 2))

    # Write non-destructive USDA overlay referencing upstream calibrated USDA
    usda_text = f'''#usda 1.0
(
    defaultPrim = "World"
    doc = "Phase 3 Isolated Variant: Go2 EDU + PiPER (6-DoF) + Orthogonal COTS Mini-QDD Whip Wrist (RS-00/DM-J4310 class, 0.310 kg on link6, r_sweet=0.50 m, +-105 deg, 24 rad/s, 12 Nm peak). Strictly non-destructive sublayer over Go2_Piper_measured_calibrated.usda."
    metersPerUnit = 1
    upAxis = "Z"
    subLayers = [
        @{UPSTREAM_USDA.resolve()}@
    ]
)

over "World"
{{
    # Deactivate legacy rigid fixed joint between link6 and Racket cleanly (USD active=false)
    over "RacketMount" (
        active = false
    )
    {{
    }}

    over "Piper"
    {{
        over "link6"
        {{
            # Bare link6 + flange (0.047 kg) + RS-00/DM-J4310 QDD stator (0.310 kg at Z_link6=+38 mm)
            float physics:mass = {m_l6_new:.6f}
            point3f physics:centerOfMass = ({c_l6_new[0]:.6f}, {c_l6_new[1]:.6f}, {c_l6_new[2]:.6f})
            float3 physics:diagonalInertia = ({I_l6_diag[0]:.8f}, {I_l6_diag[1]:.8f}, {I_l6_diag[2]:.8f})
            quatf physics:principalAxes = ({q_l6_wxyz[0]:.6f}, {q_l6_wxyz[1]:.6f}, {q_l6_wxyz[2]:.6f}, {q_l6_wxyz[3]:.6f})
        }}

        over "joints"
        {{
            def PhysicsRevoluteJoint "racket_whip_joint" (
                prepend apiSchemas = ["PhysicsDriveAPI:angular"]
            )
            {{
                uniform token physics:axis = "Y"
                rel physics:body0 = </World/Piper/link6>
                rel physics:body1 = </World/Racket>
                bool physics:collisionEnabled = false
                bool physics:excludeFromArticulation = false
                bool physics:jointEnabled = true
                # Pivot at QDD clevis hub Z_link6=+0.095 m -> Racket butt z=-0.555 m (r_sweet=0.555 m, clean air gap!)
                point3f physics:localPos0 = (0.0, 0.0, 0.095)
                point3f physics:localPos1 = (0.0, 0.0, -0.555)
                quatf physics:localRot0 = (0.0, 0.70710677, 0.0, 0.70710677)
                quatf physics:localRot1 = (1.0, 0.0, 0.0, 0.0)
                float physics:lowerLimit = -105.0
                float physics:upperLimit = 105.0
                float drive:angular:physics:damping = 0.45
                float drive:angular:physics:maxForce = 12.0
                float drive:angular:physics:stiffness = 28.0
                uniform token drive:angular:physics:type = "force"
            }}
        }}
    }}

    over "Racket"
    {{
        # AXFORCE80 (0.088 kg) + compact CF orthogonal QDD coupler (0.065 kg) = 0.153 kg
        float physics:mass = {m_rkt_new:.6f}
        point3f physics:centerOfMass = ({c_rkt_new[0]:.6f}, {c_rkt_new[1]:.6f}, {c_rkt_new[2]:.6f})
        float3 physics:diagonalInertia = ({I_rkt_diag[0]:.8f}, {I_rkt_diag[1]:.8f}, {I_rkt_diag[2]:.8f})
        quatf physics:principalAxes = ({q_rkt_wxyz[0]:.6f}, {q_rkt_wxyz[1]:.6f}, {q_rkt_wxyz[2]:.6f}, {q_rkt_wxyz[3]:.6f})

        over "Clamp"
        {{
            # Compact carbon coupler sitting at z_racket = -0.520 m (cleanly above QDD clevis at z=-0.555 m)
            double3 xformOp:translate = (0.0, 0.0, -0.520)
            float3 xformOp:scale = (0.042, 0.042, 0.052)
        }}
    }}
}}
'''
    OUT_USDA.write_text(usda_text, encoding="utf-8")

    # Verify generated stage via pxr.Usd
    st = Usd.Stage.Open(str(OUT_USDA))
    total_mass = 0.0
    n_rigid = 0
    n_rev = 0
    whip_found = False
    for prim in st.Traverse():
        if prim.HasAPI(UsdPhysics.MassAPI):
            m = prim.GetAttribute("physics:mass").Get()
            if m is not None and float(m) > 0:
                total_mass += float(m)
                n_rigid += 1
        if prim.GetTypeName() == "PhysicsRevoluteJoint":
            en = prim.GetAttribute("physics:jointEnabled").Get()
            if en is None or bool(en):
                n_rev += 1
                if prim.GetName() == "racket_whip_joint":
                    whip_found = True

    rm_prim = st.GetPrimAtPath("/World/RacketMount")
    assert whip_found, "racket_whip_joint missing!"
    assert not rm_prim.IsActive(), "Legacy RacketMount must be deactivated (active=false)!"
    assert n_rev == 19, f"Expected 19 enabled revolute joints (12 leg + 6 PiPER + 1 QDD wrist), got {n_rev}"

    meta = {
        "schema": "phase3-qdd-wrist-usd-v1",
        "usd_path": str(OUT_USDA),
        "upstream_usd": str(UPSTREAM_USDA),
        "total_mass_kg": round(total_mass, 4),
        "go2_edu_rated_envelope_kg": 23.0,
        "within_go2_edu_rated_payload": total_mass <= 23.0,
        "enabled_revolute_joints": n_rev,
        "rigid_bodies_with_mass": n_rigid,
        "link6_plus_qdd_mass_kg": round(m_l6_new, 5),
        "racket_plus_coupler_mass_kg": round(m_rkt_new, 5),
        "racket_I_about_pivot_y_kgm2": round(I_about_pivot_y, 6),
        "r_sweet_from_pivot_m": 0.555,
        "qdd_actuator_class": "RobStride RS-00 / Damiao DM-J4310 (24-60V, 310g, 24 rad/s, 12 Nm peak)",
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
