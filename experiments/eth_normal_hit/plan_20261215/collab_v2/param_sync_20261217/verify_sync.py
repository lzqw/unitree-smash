"""Standalone read-only sync test. Run from an unpacked bundle with Python 3.10+ and NumPy."""
from hashlib import sha256
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(name):
    return sha256((HERE / name).read_bytes()).hexdigest()


def validate():
    from overlay_runtime import load_overlay_spec, apply_sysid_overlay_to_config, revert_sysid_overlay_on_config
    name = "sim2real_sysid_overlay_v1.json"
    before = "sim2real_sysid_overlay_v1.before_1_1_0.json"
    spec = load_overlay_spec(HERE / name)
    old = load_overlay_spec(HERE / before)
    cat = spec["performance_catalog"]
    rows = cat["records"]
    require(digest(name) == "98475b895b938116cc3b472660791b3e430b83465dd315e8f8bdcc7d94bb5b24", "new configuration checksum")
    require(digest(before) == cat["baseline_overlay_sha256"] == "a63bc95c4008ee5f94f81356546186ddb16f7bd6b11179c0cdaf2bbaac23855a", "rollback checksum")
    require(spec["version"] == "1.1.0" and spec["enabled"] is False, "default-off")
    require(spec["promote_to_default_allowed"] is False and spec["isolated_comparison_only"] is True, "isolation")
    require(cat["policy"]["apply_catalog_as_overrides"] is False, "reference isolation")
    for rec in rows.values():
        require(rec["production_enabled"] is False and bool(rec["sources"]), "record eligibility")
        require(set(rec["sources"]) <= cat["sources"].keys(), "source lookup")
    for conflict in cat["conflicts"]:
        require(set(conflict["records"]) <= rows.keys(), "conflict lookup")
    for group in ("safety_ceilings_immutable", "static_sensor_noise", "go2_leg_actuator", "piper_pos_servo_0xAD"):
        for key, param in old[group].items():
            if isinstance(param, dict) and "value" in param:
                require(param["value"] == spec[group][key]["value"], key)
    require(spec["safety_ceilings_immutable"]["go2_bms_sum12_limit_nm"]["max_burst_s"] == 0.03, "burst")
    r9 = rows["R9_reference"]["values"]
    fixture = json.loads((HERE / "r9_subset.json").read_text(encoding="utf-8"))
    as_namespace = lambda obj: SimpleNamespace(**{k: tuple(v) if isinstance(v, list) else v for k, v in obj.items()})
    base = SimpleNamespace(robot=as_namespace(r9["robot"]), constraints=as_namespace(r9["constraints"]),
                           obs_noise=as_namespace(fixture["obs_noise"]), domain_rand=as_namespace(fixture["domain_rand"]))
    initial = copy.deepcopy(base)
    off, off_receipt = apply_sysid_overlay_to_config(base, spec)
    active, receipt = apply_sysid_overlay_to_config(base, spec, force_enable=True)
    require(not off_receipt.enabled and off == initial and base == initial, "disabled config and input")
    require(receipt.enabled and active != base, "explicit comparison")
    require(active.robot == initial.robot and active.constraints == initial.constraints, "R9 limits")
    require(active == apply_sysid_overlay_to_config(base, old, force_enable=True)[0], "same numerical settings")
    require(revert_sysid_overlay_on_config(active, receipt) == initial, "full comparison rollback")
    return dict(status="PASS", version=spec["version"], records=len(rows), sources=len(cat["sources"]),
                conflicts=len(cat["conflicts"]), sha256=digest(name), default_enabled=False,
                reference_only=True, fixture="R9 subset", comparison_rollback=True)


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
