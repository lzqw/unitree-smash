import json
from pathlib import Path
for m in ('ppo','amp'):
    p=Path(__file__).resolve().parent/'final'/f'{m}.jsonl'
    if not p.exists():continue
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    print(m, 'i val | reward dist z air vx incline | own front touch forward attack net target stable complete | elapsed')
    for row in [*[r for r in rows if r['validation']][-2:],rows[-1]]:
        print(*[round(row[k],4) for k in ('i','validation','reward','dist','root_z','airborne','vx','inclination','own','front','hit','forward','attack','net','target','stable','complete','elapsed')])
