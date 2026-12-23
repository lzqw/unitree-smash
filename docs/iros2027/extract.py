"""Freeze local summaries, with no machine-specific file paths or raw sensor streams."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HW = '73e05aaedd44574c8fe18d598cd87148598fbdde'
DATA = Path(__file__).resolve().parent / 'data'


def dump(name, obj):
    (DATA / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def table(name, rows):
    with (DATA / name).open('w', newline='') as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def hardware():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(DATA.parents[2]), *args])

    rows = []
    files = git('ls-tree', '-r', '--name-only', HW, 'sim2real_test/live_logs').decode().splitlines()
    for path in files:
        if not path.endswith('_summary.json') or path.count('/') != 2:
            continue
        raw = git('show', HW + ':' + path)
        rec = json.loads(raw)
        row = {k: rec.get(k) for k in ['timestamp', 'stage', 'outcome', 'samples',
                                      'max_tilt_deg', 'motor_temp_peak_c', 'controller_track']}
        rows.append(dict(row, sha256=hashlib.sha256(raw).hexdigest(),
                         source=f'https://github.com/lzqw/unitree-smash/blob/{HW}/{path}'))
    table('hardware.csv', rows)


def snapshot(workspace):
    hashes = {}

    def source(path):
        raw = (workspace / path).read_bytes()
        hashes[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, str) and obj.startswith('/'):
            return Path(obj).name
        return obj

    for code in ('REAL_SHUTTLE/exp1_correct_v2/run_exp1_correct.py',
                 'REAL_SHUTTLE/exp1_correct_v2/unitree_action_corrector_v2_clean.py',
                 'EXP-paper/EXP2_new/scripts/eval_grounded_common_target.py',
                 'EXP-paper/EXP2_new/scripts/eval_jumpsmash_common_target.py'):
        hashes[code] = hashlib.sha256((workspace / code).read_bytes()).hexdigest()
    v2 = source('EXP-paper/EXP1_correct_v2/data/M_ours_sim/episodes.json')
    dump('step32c.json', clean(v2['summary']))
    fields = ('case_id zone_key start_xy_m AHR TSR_rel TSR_str SRR_rel SRR_str CSSR_rel '
              'CSSR_str LRS bms_safe body_landing robot_net_fault shuttle_net_contact first_landing_m')
    table('step32c.csv', [{k: e[k] for k in fields.split()} for e in v2['episodes']])
    dump('target_protocol.json', clean(source('EXP-paper/EXP2_new/frozen_protocol.json')))
    target = []
    for method in ('grounded', 'jumpsmash'):
        for panel in 'AB':
            path = f'EXP-paper/EXP2_new/data/{method}_Panel{panel}/episodes.json'
            if not (workspace / path).is_file():
                continue
            run = source(path)
            assert len(run['episodes']) == 384
            for e in run['episodes']:
                keys = ('case_id zone_key start_xy_m HR AHR LRS in_target feet_at_hit airborne_at_hit '
                        'body_landing robot_net_fault shuttle_net_contact theta_out_deg v_out_mps '
                        'z_hit_m T_flight_ms T_net_ms first_landing_m').split()
                target.append(dict(method=method, target=panel, **{k: e.get(k) for k in keys}))
    table('targets.csv', target)
    calib = source('fzmotion_review_d207cbd.json')
    dump('calibration.json', {k: v for k, v in calib.items() if k != 'clock_test'})
    dump('sources.json', hashes)


if __name__ == '__main__':
    hardware()
    if len(sys.argv) > 1:
        snapshot(Path(sys.argv[1]))
