"""Сводная разметка и согласие разметчиков (задача 1.5).
Собирает метки обоих раундов из личных файлов и пишет:
  data/labels.csv              - метки каждого разметчика и метка большинства для всех размеченных эпизодов
  results/agreement.csv        - альфа Криппендорфа с bootstrap-интервалом и попарные совпадения
  results/disagreements.csv    - эпизоды второго раунда, где разметчики разошлись
Запуск из любой папки: python annotation/publish_labels.py
"""
import csv
import io
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROUND2 = ROOT / 'annotation' / 'round2'
PEOPLE = ['A1', 'A3', 'A4']
POS, NEG = 'осмысленно', 'неосмысленно'
LABEL_MAP = {'1': POS, '0': NEG, POS: POS, NEG: NEG}
SOURCE = {'ppo_batch2': 'batch2', 'ppo_lab3': 'lab3', 'random': 'random', 'sweep': 'sweep'} # имена источников в ключе -> в labels.csv
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
N_BOOT, BOOT_SEED = 1000, 7


def read_csv(path):
    """Строки CSV из Google Sheets или Excel: UTF-8 или cp1251, разделитель , или ;"""
    data = Path(path).read_bytes()
    for encoding in ('utf-8-sig', 'cp1251'):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    delimiter = ';' if text.splitlines()[0].count(';') > text.splitlines()[0].count(',') else ','
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def write_csv(rows, path):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def majority(votes):
    top = Counter(v for v in votes if v).most_common()
    return '' if not top or (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0]


def alpha(units):
    """Альфа Криппендорфа для номинальных меток, units - списки меток по эпизодам (учитываются эпизоды с 2+ метками)"""
    o = Counter()
    for u in units:
        u = [v for v in u if v]
        for i in range(len(u)):
            for j in range(len(u)):
                if i != j and len(u) > 1:
                    o[(u[i], u[j])] += 1 / (len(u) - 1)
    n = sum(o.values())
    nc = Counter()
    for (a, _), w in o.items():
        nc[a] += w
    d_obs = sum(w for (a, b), w in o.items() if a != b) / n
    d_exp = sum(nc[a] * nc[b] for a in nc for b in nc if a != b) / (n * (n - 1))
    return 1.0 if d_exp == 0 else 1 - d_obs / d_exp


def boot_ci(units):
    rng = random.Random(BOOT_SEED)
    vals = sorted(alpha([units[rng.randrange(len(units))] for _ in units]) for _ in range(N_BOOT))
    return vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT) - 1]


# раунд 1: lab3, ep01-ep52, метки уже собраны в audit/annotations.csv
seeds = {e['id']: e['seed'] for e in map(json.loads, open(ROOT / 'data' / 'lab3_raw.jsonl', encoding='utf-8')) if e}
round1 = defaultdict(dict)
for r in read_csv(ROOT / 'audit' / 'annotations.csv'):
    round1[r['id']][r['annotator']] = r['label'].strip()
rows = []
for i in sorted(round1):
    votes = [round1[i].get(p, '') for p in PEOPLE]
    rows.append({'id': i, 'source': 'lab3', 'seed': seeds[i], 'round': 1, 'annot_id': i,
                 **{f'label_{p}': v for p, v in zip(PEOPLE, votes)}, 'n_labels': sum(1 for v in votes if v), 'majority': majority(votes)})

# раунд 2: 208 эпизодов, у каждого три метки, новый id связан с источником через key.csv
key = {r['id']: r for r in read_csv(ROUND2 / 'key.csv')}
round2 = defaultdict(dict)
for p in PEOPLE:
    for r in read_csv(ROUND2 / 'annotation_split' / f'annotations_{p}.csv'):
        raw = (r.get('label') or '').strip()
        round2[r['id'].strip()][p] = LABEL_MAP[raw[:-2] if raw.endswith('.0') else raw]
for i in sorted(key):
    votes = [round2[i].get(p, '') for p in PEOPLE]
    rows.append({'id': key[i]['orig_id'], 'source': SOURCE[key[i]['source']], 'seed': key[i]['seed'], 'round': 2, 'annot_id': i,
                 **{f'label_{p}': v for p, v in zip(PEOPLE, votes)}, 'n_labels': sum(1 for v in votes if v), 'majority': majority(votes)})

assert len({(r['source'], r['id']) for r in rows}) == len(rows), 'эпизод встречается дважды'
assert all(r['majority'] in (POS, NEG) for r in rows), 'есть эпизод без метки большинства'
write_csv(rows, ROOT / 'data' / 'labels.csv')


def agreement_row(scope, part):
    units = [[r[f'label_{p}'] for p in PEOPLE] for r in part]
    lo, hi = boot_ci(units)
    return {'scope': scope, 'n': len(part), 'annotators': len(PEOPLE), 'alpha': round(alpha(units), 3),
            'alpha_lo': round(lo, 3), 'alpha_hi': round(hi, 3), 'unanimous': sum(len(set(u)) == 1 for u in units),
            **{f'agree_{a}_{b}': sum(r[f'label_{a}'] == r[f'label_{b}'] for r in part) for a, b in combinations(PEOPLE, 2)}}


r2 = [r for r in rows if r['round'] == 2]
agreement = [agreement_row('round2_all', r2)]
agreement += [agreement_row(f'round2_{s}', [r for r in r2 if r['source'] == s]) for s in ('batch2', 'random', 'sweep', 'lab3')]
agreement.append(agreement_row('round1_core', [r for r in rows if r['round'] == 1 and r['n_labels'] == 3]))
(ROOT / 'results').mkdir(exist_ok=True)
write_csv(agreement, ROOT / 'results' / 'agreement.csv')

# расхождения второго раунда и факты о маршруте из чистого среза
slice2 = {e['id']: e for e in map(json.loads, open(ROUND2 / 'slice.jsonl', encoding='utf-8'))}


def route_facts(e):
    """Смотрит ли агент в конце на подходящий объект, был ли возврат в клетку и сколько клеток в пути"""
    x, y, d = e['path'][-1]
    faces = any(o['matches_mission'] and (o['x'], o['y']) == (x + DIRS[d][0], y + DIRS[d][1]) for o in e['objects'])
    cells = [tuple(c) for c in e['cells']]
    cells = [c for k, c in enumerate(cells) if k == 0 or c != cells[k - 1]]
    return int(faces), int(len(cells) != len(set(cells))), len(cells)


disagreements = []
for r in r2:
    if len({r[f'label_{p}'] for p in PEOPLE}) > 1:
        faces, revisit, n_cells = route_facts(slice2[r['annot_id']])
        disagreements.append({'id': r['id'], 'source': r['source'], 'annot_id': r['annot_id'], **{f'label_{p}': r[f'label_{p}'] for p in PEOPLE},
                              'majority': r['majority'], 'faces_target_at_end': faces, 'revisit': revisit, 'cells_on_path': n_cells})
write_csv(disagreements, ROOT / 'results' / 'disagreements.csv')

print(f'labels.csv: {len(rows)} эпизодов, метки большинства {dict(Counter(r["majority"] for r in rows))}')
print(f'альфа на втором раунде: {agreement[0]["alpha"]} [{agreement[0]["alpha_lo"]}, {agreement[0]["alpha_hi"]}], расхождений {len(disagreements)}')
