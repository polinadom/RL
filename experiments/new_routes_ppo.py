"""Новые карты PPO на сидах 200–249.

Агент — новый PPO из models/ppo_gotolocal_new/, не исходный агент 252 эпизодов.
Пороги и правило крюка читаются из configs/hook_criterion.json и не подбираются.
Существующие random/sweep маршруты и их разметка не перезаписываются.

Запуск из корня репозитория:
    python experiments/new_routes_ppo.py
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import gymnasium as gym
import numpy as np

# На этой машине tensorboard тянет сломанный tensorflow/protobuf.
import types
_tb = types.ModuleType("torch.utils.tensorboard")

class _SummaryWriter:
    def __init__(self, *args, **kwargs):
        pass

    def add_scalar(self, *args, **kwargs):
        pass

    def close(self):
        pass

_tb.SummaryWriter = _SummaryWriter
sys.modules["torch.utils.tensorboard"] = _tb

from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k08_common as k
import new_routes as nr

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "hook_criterion.json").read_text(encoding="utf-8"))
R_STAR = json.loads((ROOT / "configs" / "r_star.json").read_text(encoding="utf-8"))["r_star"]
WEIGHTS = ROOT / "models" / "ppo_gotolocal_new" / "ppo_gotolocal_new.zip"
META = ROOT / "models" / "ppo_gotolocal_new" / "train_meta.json"
OUT = ROOT / "annotation" / "new_routes_ppo"
MAPS = OUT / "maps"
RAW = ROOT / "data" / "new_routes_ppo_raw.jsonl"
SEND = OUT / "to_send"
ENV_ID = "BabyAI-GoToLocal-v0"
SEED_LO, SEED_HI = CFG["seeds"]
RAW_T = CFG["raw_threshold"]
KALMAN_T = CFG["kalman_threshold"]
SHUFFLE_SEED = 20261223
POLICY = "ppo_new"
INSTRUCTION_SRC = ROOT / "annotation" / "new_routes" / "instruction.md"
COLORS = ["red", "green", "blue", "purple", "yellow", "grey"]
TYPES = ["ball", "box", "key"]
SPLIT = {
    "A1": (1, 17),
    "A3": (18, 34),
    "A4": (35, 50),
}


def policy_obs(env):
    agent = env.unwrapped
    image = agent.gen_obs()["image"].astype(np.float32).reshape(-1) / 10.0
    direction = np.zeros(4, dtype=np.float32)
    direction[int(agent.agent_dir)] = 1.0
    color = np.zeros(len(COLORS), dtype=np.float32)
    color[COLORS.index(agent.instrs.desc.color)] = 1.0
    typ = np.zeros(len(TYPES), dtype=np.float32)
    typ[TYPES.index(agent.instrs.desc.type)] = 1.0
    return np.concatenate([image, direction, color, typ])


def run_episode(env, model, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(seed=seed)
    targets = nr.targets_of(env)
    kind = nr.kind_of(env, targets)
    frame = env.unwrapped.grid.render(nr.TILE, (-1, -1), None)
    agent = env.unwrapped
    start = (int(agent.agent_pos[0]), int(agent.agent_pos[1]), int(agent.agent_dir))
    positions = [start]
    terminated = truncated = False
    reward = 0.0
    obs = policy_obs(env)
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        _, reward, terminated, truncated, _ = env.step(int(action))
        agent = env.unwrapped
        positions.append((int(agent.agent_pos[0]), int(agent.agent_pos[1]), int(agent.agent_dir)))
        obs = policy_obs(env)
    return {
        "seed": seed,
        "policy": POLICY,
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


def flags_of(episode):
    e0 = bool(episode["env_success"])
    e1 = e0 and episode["steps"] <= 1.5 * episode["optimal"]
    e2 = e0 and not episode["revisit"]
    e3 = e1 and e2
    e4 = e0 and episode["reward"] >= R_STAR - 1e-9
    raw_ok = e0 and round(episode["excess"], 3) <= RAW_T
    kalman_ok = e0 and round(episode["kalman"], 3) <= KALMAN_T
    return {
        "E0": int(e0),
        "E1": int(e1),
        "E2": int(e2),
        "E3": int(e3),
        "E4": int(e4),
        "raw_pass": int(raw_ok),
        "kalman_pass": int(kalman_ok),
        "raw_E2": int(e2 and round(episode["excess"], 3) <= RAW_T),
        "kalman_E2": int(e2 and round(episode["kalman"], 3) <= KALMAN_T),
    }


def instruction_for_ppo():
    text = INSTRUCTION_SRC.read_text(encoding="utf-8")
    text = text.replace(
        "`annotation/new_routes/maps/n001.png` … `n100.png`",
        "`annotation/new_routes_ppo/maps/p001.png` … `p050.png`",
    )
    text = text.replace("`data/new_routes_raw.jsonl`", "`data/new_routes_ppo_raw.jsonl`")
    text = text.replace("`results/new_routes.csv`", "`results/new_routes_ppo.csv`")
    return text


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pack_archive(annotator, ids, instruction_text):
    folder = SEND / f"K08_ppo_{annotator}"
    if folder.exists():
        shutil.rmtree(folder)
    maps_dir = folder / "maps"
    maps_dir.mkdir(parents=True)
    (folder / "instruction.md").write_text(instruction_text, encoding="utf-8")
    rows = []
    for public_id in ids:
        shutil.copy2(MAPS / f"{public_id}.png", maps_dir / f"{public_id}.png")
        rows.append({
            "id": public_id,
            "image": f"maps/{public_id}.png",
            "annotator": annotator,
            "label": "",
            "instruction_version": "2.1",
            "elapsed_seconds": "",
            "comment": "",
        })
    write_csv(
        folder / f"annotations_{annotator}.csv",
        ["id", "image", "annotator", "label", "instruction_version", "elapsed_seconds", "comment"],
        rows,
    )
    zip_path = SEND / f"K08_ppo_{annotator}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, Path(f"K08_ppo_{annotator}") / path.relative_to(folder))
    return zip_path, len(ids)


def main():
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"нет весов {WEIGHTS}; сначала python experiments/train_ppo_new.py")
    meta = json.loads(META.read_text(encoding="utf-8"))
    if meta.get("is_original_agent_from_252_episodes"):
        raise RuntimeError("метаданные не должны называть этот агент исходным")
    assert SEED_LO == 200 and SEED_HI == 249
    seeds = list(range(SEED_LO, SEED_HI + 1))
    model = PPO.load(str(WEIGHTS), device="cpu")
    env = gym.make(ENV_ID)
    episodes = []
    for seed in seeds:
        episode = run_episode(env, model, seed)
        values = nr.series_of(episode)
        episode["optimal"] = values[0]
        episode["excess"] = nr.peak_excess(values)
        episode["kalman"] = nr.kalman_innovation(values)
        episode.update(nr.label_of(episode, episode["excess"]))
        episode.update(flags_of(episode))
        episodes.append(episode)
    env.close()

    order = episodes[:]
    random.Random(SHUFFLE_SEED).shuffle(order)
    for index, episode in enumerate(order, start=1):
        episode["public_id"] = f"p{index:03d}"

    MAPS.mkdir(parents=True, exist_ok=True)
    for old in MAPS.glob("p*.png"):
        old.unlink()
    for episode in order:
        nr.draw(episode, MAPS / f"{episode['public_id']}.png")

    raw_rows = []
    for episode in episodes:
        raw_rows.append({key: episode[key] for key in (
            "public_id", "seed", "policy", "mission", "steps", "optimal", "reward",
            "terminated", "truncated", "env_success", "positions", "kind",
            "excess", "kalman", "faces_target", "revisit", "hook", "label",
            "E0", "E1", "E2", "E3", "E4", "raw_pass", "kalman_pass", "raw_E2", "kalman_E2")})
    with RAW.open("w", encoding="utf-8") as handle:
        for row in raw_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_csv(
        OUT / "key.csv",
        ["public_id", "policy", "seed", "env_success", "steps", "reward"],
        [{
            "public_id": episode["public_id"],
            "policy": episode["policy"],
            "seed": episode["seed"],
            "env_success": episode["env_success"],
            "steps": episode["steps"],
            "reward": episode["reward"],
        } for episode in order],
    )
    write_csv(
        OUT / "labels_criterion.csv",
        ["id", "image", "annotator", "label", "instruction_version", "faces_target", "revisit", "hook"],
        [{
            "id": episode["public_id"],
            "image": f"maps/{episode['public_id']}.png",
            "annotator": "criterion_v1",
            "label": episode["label"],
            "instruction_version": "2.1",
            "faces_target": episode["faces_target"],
            "revisit": episode["revisit"],
            "hook": episode["hook"],
        } for episode in order],
    )
    write_csv(
        OUT / "annotations_template.csv",
        ["id", "image", "annotator", "label", "instruction_version", "elapsed_seconds", "comment"],
        [{
            "id": episode["public_id"],
            "image": f"maps/{episode['public_id']}.png",
            "annotator": "",
            "label": "",
            "instruction_version": "2.1",
            "elapsed_seconds": "",
            "comment": "",
        } for episode in order],
    )

    instruction_text = instruction_for_ppo()
    (OUT / "instruction.md").write_text(instruction_text, encoding="utf-8")

    per_episode = []
    for episode in order:
        per_episode.append({
            "public_id": episode["public_id"],
            "seed": episode["seed"],
            "policy": episode["policy"],
            "agent": "ppo_gotolocal_new",
            "is_original_agent": 0,
            "mission": episode["mission"],
            "steps": episode["steps"],
            "optimal": episode["optimal"],
            "reward": round(episode["reward"], 6),
            "env_success": episode["env_success"],
            "E0": episode["E0"],
            "E1": episode["E1"],
            "E2": episode["E2"],
            "E3": episode["E3"],
            "E4": episode["E4"],
            "revisit": episode["revisit"],
            "excess": episode["excess"],
            "kalman": episode["kalman"],
            "raw_pass": episode["raw_pass"],
            "kalman_pass": episode["kalman_pass"],
            "raw_E2": episode["raw_E2"],
            "kalman_E2": episode["kalman_E2"],
            "faces_target": episode["faces_target"],
            "hook": episode["hook"],
            "machine_label": episode["label"],
            "label_source": "machine_criterion_v1",
        })
    k.save(per_episode, "new_routes_ppo.csv")

    scored = [{
        "human": episode["label"],
        "env_success": episode["env_success"],
        "revisit": episode["revisit"],
        "excess": episode["excess"],
        "kalman": episode["kalman"],
        "E0": episode["E0"],
        "E1": episode["E1"],
        "E2": episode["E2"],
        "E3": episode["E3"],
        "E4": episode["E4"],
        "raw_pass": episode["raw_pass"],
        "kalman_pass": episode["kalman_pass"],
        "raw_E2": episode["raw_E2"],
        "kalman_E2": episode["kalman_E2"],
    } for episode in episodes]
    # k.evaluate ждёт human; здесь human = машинная метка, это явно указано в таблице.
    rules = {
        "E0": lambda episode: episode["E0"],
        "E1": lambda episode: episode["E1"],
        "E2": lambda episode: episode["E2"],
        "E3": lambda episode: episode["E3"],
        "E4": lambda episode: episode["E4"],
        "raw": lambda episode: episode["raw_pass"],
        "kalman": lambda episode: episode["kalman_pass"],
        "raw+E2": lambda episode: episode["raw_E2"],
        "kalman+E2": lambda episode: episode["kalman_E2"],
    }
    summary = []
    e2_metrics = k.evaluate(scored, rules["E2"])
    for name, predict in rules.items():
        metrics = k.evaluate(scored, predict)
        summary.append({
            "label_source": "machine_criterion_v1_not_human",
            "agent": "ppo_gotolocal_new",
            "is_original_agent": 0,
            "group": "ppo_new",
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
    k.save(summary, "new_routes_ppo_machine.csv")

    SEND.mkdir(parents=True, exist_ok=True)
    archive_info = []
    for annotator, (lo, hi) in SPLIT.items():
        ids = [f"p{index:03d}" for index in range(lo, hi + 1)]
        zip_path, n_maps = pack_archive(annotator, ids, instruction_text)
        archive_info.append((annotator, zip_path, n_maps, ids[0], ids[-1]))

    n_success = sum(episode["env_success"] for episode in episodes)
    n_machine = sum(episode["label"] for episode in episodes)
    readme = f"""# Новые карты PPO

Сиды 200–249, 50 эпизодов. Агент — **новый** PPO `ppo_gotolocal_new`, не исходный агент 252 размеченных эпизодов. Весов исходного PPO в репозитории нет.

Картинки `maps/p001.png`–`p050.png` перемешаны (`shuffle_seed={SHUFFLE_SEED}`). На картинке нет исхода среды и нет имени политики. Ключ — `key.csv`, его разметчикам не отправлять.

`labels_criterion.csv` — одна прогонка правила из `configs/hook_criterion.json` (`hook_min_excess=2`). Колонка `annotator` равна `criterion_v1`. Это не метки A1, A3 и A4.

Пороги оценщика 4 и 3.73 взяты с `lab3` и на этих картах не пересчитывались. Сравнение с машинной меткой — `results/new_routes_ppo_machine.csv`. FDR против людей посчитать нельзя, пока A1/A3/A4 не разметили p001–p050.

Успехов среды: {n_success}/50. Машинных «осмысленно»: {n_machine}/50.

Архивы: `to_send/K08_ppo_A1.zip` (p001–p017), `K08_ppo_A3.zip` (p018–p034), `K08_ppo_A4.zip` (p035–p050).
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print(f"эпизодов {len(episodes)}, успехов среды {n_success}, машинных осмысленных {n_machine}")
    print(f"карты {MAPS}")
    print(f"сырьё {RAW}")
    print(f"таблица {k.RESULTS / 'new_routes_ppo.csv'}")
    print(f"машинное сравнение {k.RESULTS / 'new_routes_ppo_machine.csv'}")
    for row in summary:
        print(f"{row['rule']:10} successes {row['successes']:2} fp {row['fp']}/{row['successes']} "
              f"fdr {row['fdr']} recall {row['recall']} same_as_e2 {row['same_recall_as_e2']}")
    for annotator, zip_path, n_maps, first, last in archive_info:
        print(f"архив {zip_path.name}: {n_maps} карт {first}-{last}")


if __name__ == "__main__":
    main()
