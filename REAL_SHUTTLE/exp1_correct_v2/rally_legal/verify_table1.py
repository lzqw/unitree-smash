from pathlib import Path
import csv, json, hashlib, math, re, subprocess
from PIL import Image
from scipy.stats import binomtest
root = Path('/home/autodrive/LZQW/EXP-paper/EXP1_correct_v2')
data = root / 'data'
def load(p): return json.loads(p.read_text())
names = ['M_ppo_legal','M_amp_legal','M_ours_sim','M0_d0_anchor']
episodes = {}
for name in names:
    raw = load(data/name/'episodes.json')
    s = load(data/name/'summary.json')
    assert s == raw['summary']
    assert s['serve_set']=='fixed128' and s['real_hw_caps'] and s['physics_dt_s']==.0000625
    assert s['zone_bounds_m']==[.06,.42,.62,1.2] and s['obs_delay_s']==.04 and s['d_abort_m']==.16
    n=128 if name==names[-1] else 512
    eps=raw['episodes']
    assert len(eps)==n and sorted(e['trial_global_idx'] for e in eps)==list(range(n))
    assert all(e['hw_audit']['samples_1khz']>0 for e in eps)
    episodes[name]=sorted(eps,key=lambda e:e['trial_global_idx'])
    if name in names[:2]:
        ck=Path(s['actor_ckpt'])
        assert s['method']==name.split('_')[1] and s['jump_policy']=='scratch_single_actor' and not s['posthit_loco_standup'] and not s['action_corrector_ckpt']
        assert s['actor_ckpt_sha256']==hashlib.sha256(ck.read_bytes()).hexdigest() 
        assert s['loco_ckpt'] is None and s['bridge_ckpt'] is None and not s['residual_controller']
        assert s['training']['initialization']=='random' and s['training_updates']==s['training']['iterations'] and s['training']['protocol']=='rally-v2'
        assert s['training_iteration']==load(ck.parent/'audit.json')['methods'][s['method']]['selected']
        assert s['reference']==('procedural' if s['method']=='amp' else None)
        assert s['t_handoff_min_s']==s['t_handoff_nom_s']==.788 and not s['late_extend_outside_abort']
        assert s['aero_length_m']==4.1 and s['dt_clear_s']==1.05 and s['seed']==882072
        assert all(e['stage4_triggered'] is False for e in eps)
for a,b in zip(episodes[names[0]]+episodes[names[1]],episodes[names[2]]*2):
    for k in 'case_id case_idx trial_global_idx zone_key panel spawn_dir spawn_phi_deg d_xy_m delta_xy_m start_xy_m anchor_xy_m net_projected net_blocked flight_time_s'.split():
        assert a[k]==b[k],(k,a[k],b[k])
print('All 1024 trial pairs matched on 13 fields')
stats=load(root/'exp1_paper_all_tables.json')
mc=load(root/'exp1_sim_mcnemar_summary.json')['main_vs_ours']
assert [r['key'] for r in stats['table1_rows']]==names[:3] and not stats['missing_main']
assert list(mc)==names[:2]
assert stats['facts']['real_hw_caps'] and stats['facts']['t_ho_min']==.708
assert set(load(root/'exp1_hw_audit_1khz_summary.json')['runs'])==set(names+['polar41_ours_sim'])
zones=['zone_a_micro','zone_b_approach','zone_c1_extend','zone_c2_outer']
for mode,suffix in [('strict','str'),('relaxed','rel')]:
    rows=list(csv.DictReader((root/f'exp1_zone_{mode}.csv').open()))
    assert [r['RunDir'] for r in rows]==names and rows[0]['Method'].startswith('PPO')
    stem=root/f'table1_exp1_zone_{mode}'
    tex=stem.with_suffix('.tex').read_text()
    assert tex.count('{')==tex.count('}') and tex.count('$')%2==0
    assert tex.count('\\begin{')==tex.count('\\end{')
    pdf=stem.with_suffix('.pdf')
    pages=subprocess.check_output(['pdfinfo',pdf],text=True)
    assert re.search(r'Pages:\s+1\b',pages)
    text=subprocess.check_output(['pdftotext','-layout',pdf,'-'],text=True)
    assert 'PPO (from scratch)' in text and 'AMP (from scratch)' in text and 'McNemar' in text and 'Step 32C' in text
    for exclude in ['Static Jump','Vendor Walk','Raw Sprint','Prior Sequential','No Bridge','Step 29D','Strongest prior']:
        assert exclude not in text+tex
    with Image.open(stem.with_suffix('.png')) as im:
        print(mode,'PNG size',im.size,'DPI',im.info.get('dpi'))
        im.verify()
    for row in rows:
        name = row['RunDir']
        eps=episodes[name]
        groups=[('Overall_ABC1', [e for e in eps if e['zone_key']!=zones[-1]])]
        if name!=names[-1]:
            groups += [('Zone'+k, [e for e in eps if e['zone_key']==z]) for k,z in zip(['A','B','C1','C2'],zones)]
        for prefix,group in groups:
            assert len(group)==(384 if name!=names[-1] and prefix=='Overall_ABC1' else 128)
            for metric in ['AHR','TSR','SRR','CSSR']:
                k = metric if metric=='AHR' else metric+'_'+suffix
                cnt=sum(e[k] for e in group)
                value=round(100*cnt/len(group),2)
                assert float(row[prefix+'_'+metric])==value
                assert f'{value:.2f}' in tex and f'{value:.2f}' in text
                if metric=='CSSR' and prefix=='Overall_ABC1':
                    ci=binomtest(cnt,len(group)).proportion_ci(method='wilson')
                    ci_str=f'[{100*ci.low:.2f}, {100*ci.high:.2f}]'
                    assert row[prefix+'_CI95']==ci_str and ci_str in text and ci_str in tex
                    print(mode,name,cnt,len(group),value,ci_str)
    for method in names[:2]:
        pairs=[(a['CSSR_'+suffix],b['CSSR_'+suffix]) for a,b in zip(episodes[method],episodes['M_ours_sim']) if a['zone_key'] in zones[:3]]
        b,c=pairs.count((False,True)),pairs.count((True,False))
        p=min(1., 2*sum(math.comb(b+c,i) for i in range(min(b,c)+1))/(2**(b+c)))
        a=mc[method]['CSSR_'+suffix]
        assert a['n_pairs']==384 and not a['pair_mismatch'] and a['b_ours_only']==b and a['c_base_only']==c
        assert math.isclose(a['p'],p) and a['delta_pp']==round(100*(b-c)/384,2)
        print(mode,'McNemar',a)
print('Verified both Table 1 exports from raw episodes')

# Keep jump and contact diagnostics separate from the official Table 1 denominators.
with (data/'rally_jump_counts.csv').open('w') as fp:
    writer=csv.writer(fp)
    writer.writerow(['method','scope','episodes','handoffs','aborted','qualified_flight_at_100Hz',
                     'any_racket_contact','AHR','crossed_net','landed_target','TSR_str','SRR_str','CSSR_str','TSR_rel','SRR_rel','CSSR_rel',
                     'engineering_body_crossing','body_landing','numerical_failures'])
    for name in names[:2]:
        method=name.split('_')[1]
        eps=episodes[name]
        for key,group in [('A+B+C1',[e for e in eps if e['zone_key'] in zones[:3]]),
                          *[(z,[e for e in eps if e['zone_key']==z]) for z in zones],('all',eps)]:
            tries=[e for e in group if e['handoff_mode'] in ('early_settled','deadline_forced')]
            aborts=[e for e in group if e['handoff_mode']=='aborted_unreachable']
            assert all(e['handoff_pos_err_m']<=.1601 for e in tries)
            assert all(e['handoff_pos_err_m']>=.1599 for e in aborts)
            assert all(e['jump_record']['episode_index']==0 for e in group)
            counts=[method,key,len(group),len(tries),len(aborts),sum(e['qualified_flight_during_jump'] for e in tries),
                    sum(e['contact_count']>0 for e in group),
                    *[sum(e[k] for e in group) for k in ('AHR','crossed_net','landed_target','TSR_str','SRR_str','CSSR_str','TSR_rel','SRR_rel','CSSR_rel','engineering_body_crossing','body_landing','numerical_failures')]]
            writer.writerow(counts)
            if key=='A+B+C1':print(counts)

pairs=list(zip(episodes[names[0]],episodes[names[1]]))
assert all((a['handoff_mode'],a['handoff_tau_rem_s'])==(b['handoff_mode'],b['handoff_tau_rem_s']) for a,b in pairs)
metrics=['AHR','crossed_net','landed_target','TSR_str','SRR_str','CSSR_str','TSR_rel','SRR_rel','CSSR_rel']
def paired_result(group,metric):
    wins=sum(b[metric] and not a[metric] for a,b in group)
    losses=sum(a[metric] and not b[metric] for a,b in group)
    return dict(n=len(group),amp_only=wins,ppo_only=losses,amp_minus_ppo_pp=round(100*(wins-losses)/len(group),2),
                exact_mcnemar_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
by_zone={z:[(a,b) for a,b in pairs if a['zone_key']==z] for z in zones}
by_zone['A+B+C1']=[(a,b) for a,b in pairs if a['zone_key']!=zones[-1]]
res={z:{k:paired_result(group,k) for k in metrics} for z,group in by_zone.items()}
(data/'rally_paired_amp_vs_ppo.json').write_text(json.dumps(res,indent=2)+'\n')
print('AMP vs PPO',res['A+B+C1']['CSSR_str'])
