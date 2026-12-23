"""Rebuild the paper tables offline from archived flags. Python 3.10+, no dependencies."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import random
import statistics as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM = ROOT / 'EXP-paper/EXP1_correct/data'
ZONES = ('zone_a_micro', 'zone_b_approach', 'zone_c1_extend', 'zone_c2_outer')
METHODS = ('static_jump', 'vendor_walk', 'no_bridge', 'm5_2s_bridge',
           'step29d_unadapted', 'frozen_step32b', 'ours_sim')
METRICS = 'AHR TSR_rel SRR_rel CSSR_rel TSR_str SRR_str CSSR_str body_landing robot_net_fault shuttle_net_contact bms_safe'.split()


def read(name):
    with (HERE / 'data' / name).open() as f:
        return list(csv.DictReader(f))


def episodes(name):
    return json.loads((SIM / name / 'episodes.json').read_text())['episodes']


def counts(rows):
    return [sum(x[m] for x in rows) for m in METRICS]


def tab(name, header, rows):
    with (HERE / 'data' / name).open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)


def paired(a, b, metric):
    # Jointly resample all 3 offsets of each serve. Preserve panel A/B sizes.
    deltas = Counter()
    grouped = defaultdict(Counter)
    for x, y in zip(a, b, strict=True):
        d = int(y[metric]) - int(x[metric])
        deltas[d] += 1
        grouped[x['panel']][x['case_id']] += d
    rng = random.Random(20261223)
    groups = [list(g.values()) for g in grouped.values()]
    assert sorted(map(len, groups)) == [64, 64]
    dist = sorted(sum(sum(rng.choices(g, k=len(g))) for g in groups)
                  for _ in range(10000))
    return [deltas[1], deltas[-1], *[round(100*v/len(a), 2) for v in
            (deltas[1]-deltas[-1], dist[249], dist[9749])]]


def key(x):
    return x['case_id'], x['zone_key']


def audit():
    summary, changes = [], []
    raw = {}
    for m in METHODS:
        rows = episodes('M_' + m)
        assert len(rows) == len(set(map(key, rows))) == 512
        assert not any(x['net_blocked'] for x in rows)
        raw[m] = sorted(rows, key=key)
        for scope in [*ZONES, 'ABC1', 'all']:
            part = [x for x in rows if scope == 'all' or scope == x['zone_key']
                    or (scope == 'ABC1' and x['zone_key'] in ZONES[:3])]
            assert len(part) == {'all':512,'ABC1':384}.get(scope,128)
            assert len(set(x['case_id'] for x in part)) == 128
            summary.append([m, scope, len(part), *counts(part)])
    tab('comparison.csv', 'method zone n ' + ' '.join(METRICS), summary)
    gait = []
    for m in METHODS[-2:]:
        rows = [x for x in raw[m] if x['zone_key'] in ZONES[:3]]
        for k in ('post_z_end_m','post_4foot_pct','mv_slip_mps','post_hip_splay_deg'):
            v = [x['gait'][k] for x in rows if x['gait'].get(k) is not None]
            gait.append([m,k,len(v),round(st.mean(v),6)])
    tab('posture.csv','method metric n mean',gait)
    ref = raw['ours_sim']
    for m in METHODS[:-1]:
        for x, y in zip(raw[m], ref, strict=True):
            assert key(x) == key(y) and x['start_xy_m'] == y['start_xy_m']
            assert x['flight_time_s'] == y['flight_time_s']
        for metric in ('CSSR_rel','CSSR_str'):
            a, b = [[x for x in v if x['zone_key'] in ZONES[:3]] for v in (raw[m], ref)]
            changes.append([m, metric, *paired(a, b, metric)])
    tab('paired.csv', 'reference metric gains losses delta_pp p025_pp p975_pp', changes)
    tab('case_changes.csv', 'case_id zone frozen_rel ours_rel frozen_str ours_str',
        [[*key(y), *[int(r[m]) for m in ('CSSR_rel','CSSR_str') for r in (x,y)]]
         for x, y in zip(raw['frozen_step32b'],ref,strict=True)])
    a = [x for x in ref if x['zone_key'] in ZONES[:3]]
    assert all(x['first_landing_m'] == [None, None] and not x['LRS'] for x in ref)
    for metric in ('rel','str'):
        tsr, cssr = 'TSR_'+metric, 'CSSR_'+metric
        assert all(not x[cssr] or x[tsr] and x['AHR'] for x in a)
        print(metric, Counter('no_air' if not x['AHR'] else 'ball' if not x[tsr]
                             else 'joint_failure' if not x[cssr] else 'complete' for x in a))
    print('strict-only exclusion reasons', Counter(
        reason for x in a if x['CSSR_rel'] and not x['CSSR_str']
        for reason in x['rejection_reasons_str']))
    assert all(x['TSR_str'] == x['TSR_rel'] for x in a)
    for m in METHODS[-2:]:
        print(m, 'without shuttle net contact', {
            k: sum(x[k] and not x['shuttle_net_contact'] for x in raw[m]
                   if x['zone_key'] in ZONES[:3]) for k in ('CSSR_rel','CSSR_str')})
    print('anchor', counts(episodes('M0_d0_anchor')))
    polar = episodes('polar41_ours_sim')
    legal = [x for x in polar if not x['net_blocked']]
    assert len(polar) == 1824 and len(legal) == 1504
    groups = defaultdict(list)
    for x in legal:
        groups[x['d_xy_m']].append(x)
    tab('polar.csv','radius_m n CSSR_rel CSSR_str',
        [[r, len(v), sum(x['CSSR_rel'] for x in v), sum(x['CSSR_str'] for x in v)]
         for r, v in sorted(groups.items())])
    v2 = read('step32c.csv')
    assert len(v2) == 512 and set(map(key,v2)) == set(map(key,ref))
    v2 = [x for x in v2 if x['zone_key'] in ZONES[:3]]
    stats = json.loads((HERE/'data/step32c.json').read_text())['overall_abc1']
    for k in METRICS[:7] + ['LRS']:
        assert sum(x[k]=='True' for x in v2) == stats[k]['k']
    print('v2 CSSR_rel without LRS',Counter(x['shuttle_net_contact'] for x in v2
          if x['CSSR_rel']=='True' and x['LRS']=='False'))
    hw = read('hardware.csv')
    assert len(set(x['timestamp'] for x in hw)) == len(hw) == 59
    print(Counter(x['outcome'] for x in hw))
    targets = defaultdict(dict)
    for row in read('targets.csv'):
        batch = targets[row['target'],row['method']]
        assert key(row) not in batch
        batch[key(row)] = row
    extra = []
    for (p,method), batch in sorted(targets.items()):
        assert len(batch) == 384
        rows = list(batch.values())
        hits = [x for x in rows if x['in_target']=='True']
        assert all(x['LRS']=='True' for x in hits)
        extra.append([p,method,len(rows),sum(x['HR']=='True' for x in rows),
                      sum(x['LRS']=='True' for x in rows),len(hits),
                      *[round(st.mean(float(x[k]) for x in hits),2)
                        for k in ('z_hit_m','theta_out_deg','v_out_mps','T_flight_ms')]])
        if method == 'grounded':
            print(p,'feet @ target',Counter(x['feet_at_hit'] for x in hits))
        else:
            base = targets[p,'grounded']
            assert batch.keys() == base.keys()
            assert all(x['start_xy_m']==base[k]['start_xy_m'] for k,x in batch.items())
            print(p, Counter((base[k]['in_target'],x['in_target']) for k,x in batch.items()))
            print(p, 'AHR among target',Counter(x['AHR'] for x in hits))
            both = [k for k,x in batch.items() if x['in_target']==base[k]['in_target']=='True']
            print(p,len(both),'both in target, paired flight delta ms',
                  round(st.mean(float(batch[k]['T_flight_ms']) - float(base[k]['T_flight_ms']) for k in both),2))
    tab('target_summary.csv','panel method n HR LRS target z_m angle_deg v_mps flight_ms',extra)


if __name__ == '__main__':
    audit()
