"""Контрольный прогон: заново считает все результаты из сохраненных данных и сверяет их с файлами в репозитории.

Запуск из корня репозитория:
    python run_all.py

Что делает:
1. запоминает текущие CSV в results/ и data/labels.csv;
2. повторяет сохраненные эпизоды в среде (experiments/replay_check.py), собирает метки (annotation/publish_labels.py)
   и по очереди выполняет ноутбуки экспериментов;
3. сравнивает новые CSV с запомненными и печатает, что совпало, а что нет.
Ноутбуки выполняются в памяти и на диск не перезаписываются, перезаписываются только файлы результатов.
Обучения нет, прогон занимает меньше минуты на CPU. Код возврата 1, если хоть одна таблица не совпала.
"""
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
STEPS = [
    ('experiments/replay_check.py', 'results/replay_check.csv'),
    ('annotation/publish_labels.py', 'data/labels.csv, results/agreement.csv, results/disagreements.csv'),
    ('experiments/exp3_terminal.ipynb', 'results/exp3_terminal.csv'),
    ('experiments/exp1_policies.ipynb', 'results/exp1_policies.csv'),
    ('experiments/exp2_targets.ipynb', 'results/exp2_targets.csv'),
    ('experiments/improvement.ipynb', 'results/improvement.csv'),
]
CHECKED = [ROOT / 'data' / 'labels.csv'] + sorted((ROOT / 'results').glob('*.csv'))


def run(step):
    path = ROOT / step
    if path.suffix == '.py':
        subprocess.run([sys.executable, str(path)], cwd=path.parent, check=True, capture_output=True, text=True)
    else:
        nb = nbformat.read(path, as_version=4)
        NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': str(path.parent)}}).execute()


def main():
    before = {p: p.read_text(encoding='utf-8') for p in CHECKED}
    start = time.time()
    for step, outputs in STEPS:
        t = time.time()
        run(step)
        print(f'{step:36} {time.time() - t:5.1f} с  -> {outputs}')
    print(f'всего {time.time() - start:.0f} с\n')

    bad = []
    for p, old in before.items():
        same = p.exists() and p.read_text(encoding='utf-8') == old
        print(f"{'совпадает' if same else 'ОТЛИЧАЕТСЯ':10} {p.relative_to(ROOT)}")
        if not same:
            bad.append(p)
    if bad:
        print(f'\nне совпали {len(bad)} файлов, разница: git diff -- ' + ' '.join(str(p.relative_to(ROOT)) for p in bad))
        sys.exit(1)
    print('\nвсе результаты воспроизводятся')


if __name__ == '__main__':
    main()
