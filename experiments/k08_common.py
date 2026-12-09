"""Общие функции для экспериментов К08: данные, метрики, запись результатов и оформление графиков.
Все ноутбуки в experiments/ берут числа отсюда, поэтому FDR, интервал Уилсона и проверка возврата везде считаются одинаково.
"""
import csv
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
CONFIGS = ROOT / 'configs'

# сырые прогоны по источникам, метки к ним в data/labels.csv
RAW_FILES = {
    'lab3': DATA / 'lab3_raw.jsonl',
    'batch2': DATA / 'batch2_raw.jsonl',
    'random': DATA / 'exp1_random_raw.jsonl',
    'sweep': DATA / 'exp1_sweep_raw.jsonl',
}
POS = 'осмысленно'
MAX_STEPS = 64
BFS_FACTOR = 1.5 # порог бейзлайна, зафиксирован до пилота

# цвета графиков
BLUE, ORANGE = '#257de0', '#f47230'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def revisit(positions):
    """Вернулся ли агент в клетку, из которой уже ушел. Поворот на месте возвратом не считается"""
    cells = [tuple(p[:2]) for p in positions]
    path = [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]
    return len(path) != len(set(path))


def load_episodes():
    """Все размеченные эпизоды: поля сырого прогона и метка большинства.
    Добавляет source (lab3 / batch2 / random / sweep), human (1, если большинство поставило «осмысленно»),
    n_labels (сколько человек разметили эпизод), unanimous (все согласны) и revisit (был возврат в клетку)"""
    with open(DATA / 'labels.csv', encoding='utf-8') as f:
        labels = {(r['source'], r['id']): r for r in csv.DictReader(f)}
    episodes = []
    for source, path in RAW_FILES.items():
        for e in read_jsonl(path):
            lab = labels[(source, e['id'])]
            votes = [lab[k] for k in ('label_A1', 'label_A3', 'label_A4') if lab[k]]
            episodes.append({**e, 'source': source, 'policy': e.get('policy') or 'ppo',
                             'env_success': int(bool(e['env_success'])), 'human': int(lab['majority'] == POS),
                             'n_labels': len(votes), 'unanimous': int(len(set(votes)) == 1),
                             'revisit': int(revisit(e['positions']))})
    assert len(episodes) == len(labels), f'эпизодов в прогонах {len(episodes)}, а меток {len(labels)}'
    return episodes


def wilson(k, n, z=1.96):
    """95% интервал Уилсона для k успехов из n, (nan, nan) при n = 0"""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def share(k, n):
    return k / n if n else math.nan


def evaluate(episodes, predict):
    """Сравнение оценщика с меткой большинства. predict(e) - 1, если оценщик говорит «успех».
    FDR = FP / (TP + FP), то есть доля его успехов, которые люди назвали неосмысленными"""
    tp = sum(1 for e in episodes if predict(e) and e['human'])
    fp = sum(1 for e in episodes if predict(e) and not e['human'])
    fn = sum(1 for e in episodes if not predict(e) and e['human'])
    tn = len(episodes) - tp - fp - fn
    n, s = len(episodes), tp + fp
    sr_lo, sr_hi = wilson(s, n)
    fdr_lo, fdr_hi = wilson(fp, s)
    rec_lo, rec_hi = wilson(tp, tp + fn)
    return {'n': n, 'successes': s, 'success_rate': share(s, n), 'sr_lo': sr_lo, 'sr_hi': sr_hi,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'fdr': share(fp, s), 'fdr_lo': fdr_lo, 'fdr_hi': fdr_hi,
            'recall': share(tp, tp + fn), 'recall_lo': rec_lo, 'recall_hi': rec_hi,
            'fpr': share(fp, fp + tn), 'agreement': share(tp + tn, n)}


def fisher_exact(a, b, c, d):
    """Двусторонний точный тест Фишера для таблицы [[a, b], [c, d]]"""
    row1, row2, col1, n = a + b, c + d, a + c, a + b + c + d
    prob = lambda x: math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(n, col1)
    p_obs = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, col1 - row2), min(row1, col1) + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def save(rows, name):
    """Пишет строки в results/<name>, округляет до 3 знаков и возвращает таблицу"""
    df = pd.DataFrame(rows).round(3)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / name, index=False)
    return df


def dot_ci(ax, x, value, lo, hi, color, label=None, side=1):
    """Точка с отрезком интервала и подписью значения справа (side=1) или слева (side=-1)"""
    ax.plot([x, x], [lo, hi], color=color, lw=2, solid_capstyle='round')
    ax.plot(x, value, 'o', ms=8, color=color, mec='white', mew=2, label=label)
    ax.annotate(f'{value:.0%}', (x, value), xytext=(8 * side, 0), textcoords='offset points',
                ha='left' if side > 0 else 'right', va='center', fontsize=8, color=INK)


def style_ax(ax, title, names):
    """Оформление панели: доли от 0 до 100%, легкая сетка, без рамки"""
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.set_xticks(range(len(names)), names, fontsize=9, color=INK)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
