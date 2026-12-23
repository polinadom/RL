"""Новые карты для проверки крюка.

Критерий и пороги читаются из configs/hook_criterion.json и здесь не подбираются.
Сиды 200–249 не пересекаются с lab3 (8–59) и batch2 (60–159).
Метка считается по правилу из конфига и не видит успех среды, награду и порог оценщика.
Это одна прогонка записанного правила, не разметка A1/A3/A4.

Запуск из корня репозитория: python experiments/new_routes.py
"""
import contextlib
import csv
import io
import json
import random
import sys
import warnings
from collections import deque
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minigrid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k08_common as k

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "hook_criterion.json").read_text(encoding="utf-8"))
OUT = ROOT / "annotation" / "new_routes"
MAPS = OUT / "maps"
RAW = ROOT / "data" / "new_routes_raw.jsonl"
ENV_ID = "BabyAI-GoToLocal-v0"
TILE = 16
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
SEED_LO, SEED_HI = CFG["seeds"]
HOOK_MIN = CFG["label_rule"]["hook_min_excess"]
RAW_T = CFG["raw_threshold"]
KALMAN_T = CFG["kalman_threshold"]
Q_ACC = CFG["kalman_q"]
R_MEAS = CFG["kalman_r"]


def move(state, action, blocked):
    x, y, direction = state
    if action == 0:
        return (x, y, (direction - 1) % 4)
    if action == 1:
        return (x, y, (direction + 1) % 4)
    dx, dy = DIRS[direction]
    nxt = (x + dx, y + dy)
    if nxt in blocked:
        return (x, y, direction)
    return (nxt[0], nxt[1], direction)


def facing(state, objs):
    x, y, direction = state
    dx, dy = DIRS[direction]
    return (x + dx, y + dy) in objs


def remaining(start, blocked, objs):
    start = tuple(start)
    if facing(start, objs):
        for action in (2, 0, 1):
            if facing(move(start, action, blocked), objs):
                return 1
        return None
    queue = deque([start])
    parent = {start: None}
    found = None
    while queue:
        state = queue.popleft()
        for action in (0, 1, 2):
            nxt = move(state, action, blocked)
            if nxt in parent:
                continue
            parent[nxt] = state
            if facing(nxt, objs):
                found = nxt
                queue.clear()
                break
            queue.append(nxt)
    if found is None:
        return None
    n = 0
    state = found
    while state != start:
        n += 1
        state = parent[state]
    return n


def peak_excess(values):
    best = values[0]
    excess = 0.0
    for value in values:
        best = min(best, value)
        excess = max(excess, value - best)
    return excess


def kalman_innovation(values, q_acc=Q_ACC, r_meas=R_MEAS):
    distance = float(values[0])
    velocity = 0.0
    pdd, pdv, pvv = 1.0, 0.0, 1.0
    qdd, qdv, qvv = 0.25 * q_acc, 0.5 * q_acc, q_acc
    worst = 0.0
    for observed in values:
        distance = distance + velocity
        ndd = pdd + 2 * pdv + pvv + qdd
        ndv = pdv + pvv + qdv
        nvv = pvv + qvv
        scale = ndd + r_meas
        gain_d = ndd / scale
        gain_v = ndv / scale
        innovation = float(observed) - distance
        worst = max(worst, innovation)
        distance = distance + gain_d * innovation
        velocity = velocity + gain_v * innovation
        pdd = (1 - gain_d) * ndd
        pdv = (1 - gain_d) * ndv
        pvv = nvv - gain_v * ndv
    return worst


def targets_of(env):
    desc = env.unwrapped.instrs.desc
    desc.find_matching_objs(env.unwrapped)
    return [tuple(int(v) for v in p) for p in desc.obj_poss]


def kind_of(env, targets):
    grid = env.unwrapped.grid
    targets = set(targets)
    kind = np.zeros((grid.height, grid.width), dtype=int)
    for x in range(grid.width):
        for y in range(grid.height):
            cell = grid.get(x, y)
            if cell is None:
                continue
            if cell.type == "wall":
                kind[y, x] = 1
            elif (x, y) in targets:
                kind[y, x] = 3
            else:
                kind[y, x] = 2
    return kind


def can_forward(env):
    agent = env.unwrapped
    x, y = int(agent.agent_pos[0]), int(agent.agent_pos[1])
    dx, dy = DIRS[int(agent.agent_dir)]
    nx, ny = x + dx, y + dy
    if not (0 <= nx < agent.grid.width and 0 <= ny < agent.grid.height):
        return False
    return agent.grid.get(nx, ny) is None


def make_random_actor(seed):
    rng = np.random.default_rng(seed)

    def act(_env):
        return int(rng.integers(0, 3))

    return act


def make_sweep_actor():
    turn = 0
    phase = 0

    def act(env):
        nonlocal turn, phase
        if phase == 0:
            if can_forward(env):
                return 2
            phase = 1
        if phase == 1:
            phase = 2
            return turn
        if phase == 2:
            phase = 3
            return 2
        action = turn
        turn = 1 - turn
        phase = 0
        return action

    return act


def run_episode(env, seed, policy):
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(seed=seed)
    targets = targets_of(env)
    kind = kind_of(env, targets)
    frame = env.unwrapped.grid.render(TILE, (-1, -1), None)
    agent = env.unwrapped
    start = (int(agent.agent_pos[0]), int(agent.agent_pos[1]), int(agent.agent_dir))
    positions = [start]
    terminated = truncated = False
    reward = 0.0
    actor = make_random_actor(seed) if policy == "random" else make_sweep_actor()
    while not (terminated or truncated):
        _, reward, terminated, truncated, _ = env.step(actor(env))
        agent = env.unwrapped
        positions.append((int(agent.agent_pos[0]), int(agent.agent_pos[1]), int(agent.agent_dir)))
    return {
        "seed": seed,
        "policy": policy,
        "mission": env.unwrapped.mission,
        "steps": int(env.unwrapped.step_count),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "env_success": int(bool(terminated) and float(reward) > 0),
        "positions": positions,
        "kind": kind.tolist(),
        "frame": frame,
    }


def series_of(episode):
    kind = episode["kind"]
    objs = {(x, y) for y, row in enumerate(kind) for x, value in enumerate(row) if value == 3}
    blocked = {(x, y) for y, row in enumerate(kind) for x, value in enumerate(row) if value != 0}
    values = [remaining(pose, blocked, objs) for pose in episode["positions"]]
    if any(value is None for value in values):
        raise RuntimeError(f"нет пути: {episode['policy']} сид {episode['seed']}")
    return values


def label_of(episode, excess):
    """Правило из конфига. Успех среды и порог оценщика сюда не входят."""
    kind = episode["kind"]
    x, y, direction = episode["positions"][-1]
    dx, dy = DIRS[direction]
    faces = 0 <= y + dy < len(kind) and 0 <= x + dx < len(kind[0]) and kind[y + dy][x + dx] == 3
    revisit = k.revisit(episode["positions"])
    hook = excess >= HOOK_MIN
    meaningful = faces and not revisit and not hook
    return {
        "faces_target": int(faces),
        "revisit": int(revisit),
        "hook": int(hook),
        "label": int(meaningful),
    }


def draw(episode, path):
    image = episode["frame"].astype(np.float32) / 255.0
    height, width = len(episode["kind"]), len(episode["kind"][0])
    visits = np.zeros((height, width))
    for x, y, _ in episode["positions"]:
        visits[y, x] += 1
    occupied = {(x, y) for y, row in enumerate(episode["kind"]) for x, value in enumerate(row) if value}
    tint = np.array([0.85, 0.45, 0.15], dtype=np.float32)
    peak = visits.max() or 1
    for y in range(height):
        for x in range(width):
            if visits[y, x] == 0 or (x, y) in occupied:
                continue
            alpha = 0.25 + 0.55 * visits[y, x] / peak
            block = image[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE]
            image[y * TILE:(y + 1) * TILE, x * TILE:(x + 1) * TILE] = (1 - alpha) * block + alpha * tint
    fig, ax = plt.subplots(figsize=(4, 4.2), dpi=120)
    ax.imshow(image, origin="upper")
    for y, row in enumerate(episode["kind"]):
        for x, value in enumerate(row):
            if value == 3:
                ax.add_patch(plt.Rectangle((x * TILE + 1, y * TILE + 1), TILE - 2, TILE - 2,
                                           fill=False, edgecolor="white", linestyle="--", linewidth=1.4))
    xs = [(p[0] + 0.5) * TILE for p in episode["positions"]]
    ys = [(p[1] + 0.5) * TILE for p in episode["positions"]]
    ax.plot(xs, ys, color="white", linewidth=1.0, alpha=0.6)
    ax.scatter(xs, ys, c=np.arange(len(xs)), cmap="plasma", s=14, zorder=3)
    ax.scatter([xs[0]], [ys[0]], s=70, facecolors="none", edgecolors="black", linewidths=1.6, zorder=4)
    x, y, direction = episode["positions"][-1]
    dx, dy = DIRS[direction]
    cx, cy = (x + 0.5) * TILE, (y + 0.5) * TILE
    ax.annotate("", xy=(cx + 0.48 * TILE * dx, cy + 0.48 * TILE * dy), xytext=(cx, cy),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6), zorder=5)
    entries = {}
    seen = []
    previous = None
    for x, y, _ in episode["positions"]:
        if (x, y) != previous:
            seen.append((x, y))
            previous = (x, y)
    for index, cell in enumerate(seen, start=1):
        entries.setdefault(cell, []).append(index)
    for (x, y), nums in entries.items():
        text = ",".join(map(str, nums)) if len(nums) <= 3 else f"{nums[0]}…×{len(nums)}"
        ax.text(x * TILE + 2, y * TILE + 2, text, fontsize=6, va="top", ha="left", color="black",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.set_title(f"{episode['public_id']} · {episode['mission']}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    assert SEED_LO == 200 and SEED_HI == 249, "сиды в конфиге должны остаться 200–249"
    assert not set(range(SEED_LO, SEED_HI + 1)) & set(range(8, 160))
    seeds = list(range(SEED_LO, SEED_HI + 1))
    env = gym.make(ENV_ID)
    episodes = []
    for policy in CFG["policies"]:
        for seed in seeds:
            episode = run_episode(env, seed, policy)
            values = series_of(episode)
            episode["optimal"] = values[0]
            episode["excess"] = peak_excess(values)
            episode["kalman"] = kalman_innovation(values)
            episode.update(label_of(episode, episode["excess"]))
            episodes.append(episode)
    env.close()

    order = episodes[:]
    random.Random(CFG["shuffle_seed"]).shuffle(order)
    for index, episode in enumerate(order, start=1):
        episode["public_id"] = f"n{index:03d}"

    MAPS.mkdir(parents=True, exist_ok=True)
    for episode in order:
        draw(episode, MAPS / f"{episode['public_id']}.png")

    raw_rows = []
    for episode in episodes:
        raw_rows.append({key: episode[key] for key in (
            "public_id", "seed", "policy", "mission", "steps", "optimal", "reward",
            "terminated", "truncated", "env_success", "positions", "kind",
            "excess", "kalman", "faces_target", "revisit", "hook", "label")})
    with RAW.open("w", encoding="utf-8") as handle:
        for row in raw_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (OUT / "key.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["public_id", "policy", "seed"])
        writer.writeheader()
        for episode in order:
            writer.writerow({"public_id": episode["public_id"], "policy": episode["policy"], "seed": episode["seed"]})

    with (OUT / "labels_criterion.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["id", "image", "annotator", "label", "instruction_version", "faces_target", "revisit", "hook"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for episode in order:
            writer.writerow({
                "id": episode["public_id"],
                "image": f"maps/{episode['public_id']}.png",
                "annotator": "criterion_v1",
                "label": episode["label"],
                "instruction_version": CFG["version"],
                "faces_target": episode["faces_target"],
                "revisit": episode["revisit"],
                "hook": episode["hook"],
            })

    scored = []
    for episode in episodes:
        scored.append({
            "human": episode["label"],
            "env_success": episode["env_success"],
            "revisit": episode["revisit"],
            "excess": episode["excess"],
            "kalman": episode["kalman"],
            "policy": episode["policy"],
        })

    def e2(episode):
        return episode["env_success"] and not episode["revisit"]

    rules = {
        "E0": lambda episode: episode["env_success"],
        "E2": e2,
        "raw": lambda episode: episode["env_success"] and round(episode["excess"], 3) <= RAW_T,
        "kalman": lambda episode: episode["env_success"] and round(episode["kalman"], 3) <= KALMAN_T,
        "raw+E2": lambda episode: e2(episode) and round(episode["excess"], 3) <= RAW_T,
        "kalman+E2": lambda episode: e2(episode) and round(episode["kalman"], 3) <= KALMAN_T,
    }
    rows = []
    groups = {"all": scored}
    for policy in CFG["policies"]:
        groups[policy] = [episode for episode in scored if episode["policy"] == policy]
    for group, subset in groups.items():
        e2_metrics = k.evaluate(subset, e2)
        for name, predict in rules.items():
            metrics = k.evaluate(subset, predict)
            rows.append({
                "group": group,
                "rule": name,
                "n": metrics["n"],
                "successes": metrics["successes"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "fdr": None if metrics["fdr"] != metrics["fdr"] else round(metrics["fdr"], 3),
                "fdr_lo": None if metrics["fdr_lo"] != metrics["fdr_lo"] else round(metrics["fdr_lo"], 3),
                "fdr_hi": None if metrics["fdr_hi"] != metrics["fdr_hi"] else round(metrics["fdr_hi"], 3),
                "recall": round(metrics["recall"], 3),
                "recall_lo": round(metrics["recall_lo"], 3),
                "recall_hi": round(metrics["recall_hi"], 3),
                "e2_recall": round(e2_metrics["recall"], 3),
                "same_recall_as_e2": int(metrics["tp"] == e2_metrics["tp"] and metrics["fn"] == e2_metrics["fn"]),
            })
    k.save(rows, "new_routes.csv")
    meaningful = sum(episode["label"] for episode in episodes)
    print(f"эпизодов {len(episodes)}, осмысленных по правилу {meaningful}")
    print(f"карты {MAPS}")
    print(f"таблица {k.RESULTS / 'new_routes.csv'}")
    for row in rows:
        if row["group"] in ("all", "sweep"):
            print(f"{row['group']:6} {row['rule']:10} fp {row['fp']}/{row['successes']} "
                  f"fdr {row['fdr']} recall {row['recall']} same_as_e2 {row['same_recall_as_e2']}")


if __name__ == "__main__":
    main()
