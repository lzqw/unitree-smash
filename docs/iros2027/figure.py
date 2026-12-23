"""Create a dependency-free SVG from the frozen EXP1_correct panel."""
from collections import defaultdict
from audit import HERE, ZONES, episodes, tab


def figure():
    nodes = defaultdict(list)
    for x in episodes('polar41_ours_sim'):
        if not x['net_blocked']:
            nodes[x['d_xy_m'], x['spawn_phi_deg']].append(x)
    assert len(nodes) == 47 and all(len(v) == 32 for v in nodes.values())
    tab('directions.csv', 'radius_m phi_deg n CSSR_rel CSSR_str',
        [[r, p, len(v), sum(x['CSSR_rel'] for x in v), sum(x['CSSR_str'] for x in v)]
         for (r,p), v in sorted(nodes.items())])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="580" viewBox="0 0 1080 580">',
           '<title>Jump-smash performance by offset and heading in simulation</title>',
           '<rect width="1080" height="580" fill="#f9fafb"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#122943">']

    def label(x,y,text,size=16,bold=400,align='start',color='#122943'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{bold}" text-anchor="{align}">{text}</text>')

    label(32,43,'How far can the robot move before a jump-smash?',30,700)
    label(32,74,'Go2 + PiPER    /    16 kHz PhysX    /    L = 4.1 m    /    Fixed serve panels',17)
    label(32,121,'A   Complete success (%)',20,700)
    label(456,121,'B   Relaxed successes by starting offset (out of 32)',20,700)
    c = ['#0b7669','#a04b21']
    rows = episodes('M_ours_sim')
    for j,(name,key) in enumerate([('Relaxed','CSSR_rel'),('Strict','CSSR_str')]):
        label(110+130*j,165,name,17,700,color=c[j])
        for i,z in enumerate(ZONES):
            vals = [x[key] for x in rows if x['zone_key']==z]
            pct = sum(vals)*100/len(vals)
            y = 190 + 85*i + 29*j
            if not j:
                label(36,y+31,['A','B','C1','C2'][i],18,700)
            svg.append(f'<rect x="82" y="{y}" width="258" height="20" fill="#e2e8ed"/>')
            svg.append(f'<rect x="82" y="{y}" width="{pct*2.58:.2f}" height="20" fill="{c[j]}"/>')
            label(398,y+16,f'{pct:.1f}',16,600,'end',c[j])
    label(456,164,'r (m)',15,600)
    for i,p in enumerate(range(0,360,45)):
        label(556+i*66,164,f'{p}°',15,600,'middle')
    for j,r in enumerate(sorted({k[0] for k in nodes if k[0]>0})):
        y=179+47*j
        label(456,y+27,f'{r:.2f}',16)
        for i,p in enumerate(range(0,360,45)):
            x=525+i*66
            vals = nodes.get((r,p))
            n = sum(e['CSSR_rel'] for e in vals) if vals else None
            shade = '#e5e9ef' if n is None else ['#f6e1c9','#f0c08b','#a0d5c9','#42988d','#086861'][n//8]
            svg.append(f'<rect x="{x}" y="{y}" width="61" height="42" fill="{shade}" rx="3"/>')
            label(x+31,y+28,'–' if n is None else n,17,600,'middle',
                  '#fff' if n is not None and n>=24 else '#122943')
    label(32,540,'A   128 trials per zone. Upper bounds in meters: 0.06, 0.42, 0.62, 1.20.',15)
    label(32,564,'B   0° = −y, 90° = +x toward net. Gray cells excluded by geometry. Center (r = 0) scored 31/32.',15)
    (HERE/'results.svg').write_text('\n'.join(svg+['</g></svg>','']))


if __name__ == '__main__':
    figure()
