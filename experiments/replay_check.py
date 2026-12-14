"""Проверка сохраненных эпизодов повтором в среде.
Для каждого эпизода из data/*_raw.jsonl: reset со своим сидом, действия восстанавливаются по соседним позам
(поворот влево, вправо или шаг вперед) и проигрываются заново. Сверяю каждую позу, инструкцию, награду и флаги
terminated / truncated. Так видно, что все метрики посчитаны по настоящему поведению среды, даже если агента заново не обучать.
Результат - results/replay_check.csv. Запуск: python experiments/replay_check.py
"""
import contextlib
import csv
import io
import sys
import warnings
from pathlib import Path

import gymnasium as gym
import minigrid  # регистрирует уровни BabyAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k08_common as k

warnings.filterwarnings('ignore')
ENV_ID = 'BabyAI-GoToLocal-v0'
LEFT, RIGHT, FORWARD = 0, 1, 2


def pose(env):
    agent = env.unwrapped
    return [int(agent.agent_pos[0]), int(agent.agent_pos[1]), int(agent.agent_dir)]


def action_between(a, b):
    """Действие, которое переводит позу a в позу b. Та же поза - шаг вперед в стену или предмет"""
    if a[:2] == b[:2] and a[2] != b[2]:
        return LEFT if (a[2] - 1) % 4 == b[2] else RIGHT
    return FORWARD


def replay(env, e):
    """Список расхождений эпизода e с повтором в среде, пустой если все совпало"""
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(seed=e['seed'])
    problems = []
    if env.unwrapped.mission != e['mission']:
        problems.append('инструкция')
    if pose(env) != e['positions'][0]:
        problems.append('старт')
    reward, terminated, truncated = 0.0, False, False
    for t, (a, b) in enumerate(zip(e['positions'], e['positions'][1:]), start=1):
        _, reward, terminated, truncated, _ = env.step(action_between(a, b))
        if pose(env) != b:
            problems.append(f'поза на шаге {t}')
            break
        if (terminated or truncated) and t < e['steps']:
            problems.append(f'эпизод кончился раньше, на шаге {t}')
            break
    if not problems:
        if terminated != e['terminated'] or truncated != e['truncated']:
            problems.append('флаги конца эпизода')
        if abs(reward - e['reward']) > 1e-9:
            problems.append('награда')
        if int(terminated and reward > 0) != int(bool(e['env_success'])):
            problems.append('успех среды')
    return problems


env = gym.make(ENV_ID)
rows = []
for source, path in k.RAW_FILES.items():
    episodes = k.read_jsonl(path)
    bad = {e['id']: p for e in episodes if (p := replay(env, e))}
    rows.append({'source': source, 'episodes': len(episodes), 'replayed_ok': len(episodes) - len(bad),
                 'mismatches': '; '.join(f'{i}: {", ".join(p)}' for i, p in bad.items())})
    print(f'{source:7} {len(episodes) - len(bad)}/{len(episodes)} эпизодов совпали' + (f', расхождения: {bad}' if bad else ''))

k.RESULTS.mkdir(exist_ok=True)
with open(k.RESULTS / 'replay_check.csv', 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
assert all(r['replayed_ok'] == r['episodes'] for r in rows), 'есть эпизоды, которые не повторяются в среде'
