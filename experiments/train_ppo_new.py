"""Новый PPO для BabyAI-GoToLocal-v0.

Исходных весов агента, которым собраны 252 размеченных эпизода, в репозитории нет.
Этот скрипт обучает ДРУГОГО агента по схеме из k08.ipynb. Он не воспроизводит
сохранённые траектории lab3/batch2 и не должен так называться.

Запуск из корня репозитория:
    python experiments/train_ppo_new.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401  регистрирует BabyAI
import numpy as np
import torch

# На этой машине tensorboard тянет сломанный tensorflow/protobuf.
# Для обучения лог tensorboard не нужен.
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

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "ppo_gotolocal_new"
ENV_ID = "BabyAI-GoToLocal-v0"
TRAIN_STEPS = 300_000
TRAIN_SEED = 0
EVAL_SEEDS = list(range(1000, 1100))
COLORS = ["red", "green", "blue", "purple", "yellow", "grey"]
TYPES = ["ball", "box", "key"]
OBS_SIZE = 7 * 7 * 3 + 4 + len(COLORS) + len(TYPES)


class QuietReset(gym.Wrapper):
    """Глушим «Sampling rejected…» от BabyAI без патча класса."""

    def reset(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return super().reset(**kwargs)


def make_env():
    return QuietReset(gym.make(ENV_ID))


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


class GoToState(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-1, 1, (OBS_SIZE,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(3)

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        return policy_obs(self.env), {}

    def step(self, action):
        action = int(np.asarray(action).reshape(-1)[0])
        _, reward, terminated, truncated, info = self.env.step(action)
        return policy_obs(self.env), float(reward), terminated, truncated, info


def evaluate(model, seeds):
    env = make_env()
    successes = 0
    rewards = []
    steps = []
    for seed in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(seed=seed)
        obs = policy_obs(env)
        terminated = truncated = False
        reward = 0.0
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            _, reward, terminated, truncated, _ = env.step(int(action))
            obs = policy_obs(env)
        ok = bool(terminated) and float(reward) > 0
        successes += int(ok)
        rewards.append(float(reward))
        steps.append(int(env.unwrapped.step_count))
    env.close()
    n = len(seeds)
    return {
        "n": n,
        "successes": successes,
        "success_rate": successes / n,
        "mean_reward": float(np.mean(rewards)),
        "mean_steps": float(np.mean(steps)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_env = GoToState(make_env())
    model = PPO(
        "MlpPolicy",
        train_env,
        seed=TRAIN_SEED,
        n_steps=512,
        batch_size=128,
        n_epochs=6,
        learning_rate=3e-4,
        ent_coef=0.01,
        gamma=0.99,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
        device="cpu",
    )
    t0 = time.time()
    model.learn(TRAIN_STEPS)
    train_seconds = time.time() - t0
    weights = OUT / "ppo_gotolocal_new"
    model.save(str(weights))
    train_env.close()

    eval_stats = evaluate(model, EVAL_SEEDS)
    meta = {
        "agent_id": "ppo_gotolocal_new",
        "is_original_agent_from_252_episodes": False,
        "note": (
            "Это новый агент. Весов исходного PPO, которым собраны 252 размеченных "
            "эпизода, в репозитории нет. Повторное обучение не воспроизводит те траектории."
        ),
        "env_id": ENV_ID,
        "source_recipe": "k08.ipynb: PPO MlpPolicy, те же гиперпараметры и наблюдение",
        "train_steps": TRAIN_STEPS,
        "train_seed": TRAIN_SEED,
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 512,
            "batch_size": 128,
            "n_epochs": 6,
            "learning_rate": 3e-4,
            "ent_coef": 0.01,
            "gamma": 0.99,
            "net_arch": [128, 128],
            "device": "cpu",
            "observation": "egocentric 7x7 image/10 + direction one-hot + color/type one-hot",
            "actions": [0, 1, 2],
            "deterministic_eval": True,
        },
        "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]],
        "eval": eval_stats,
        "train_seconds": round(train_seconds, 1),
        "weights": "models/ppo_gotolocal_new/ppo_gotolocal_new.zip",
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "stable_baselines3": __import__("stable_baselines3").__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }
    (OUT / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    note = f"""# Новый PPO для новых карт

Это **не** исходный агент, которым собраны 252 размеченных эпизода в `data/`.
Весов того PPO в репозитории нет. Повторное обучение по `k08.ipynb` те траектории не воспроизводит.

Агент обучен заново скриптом `experiments/train_ppo_new.py` по той же схеме, что в `k08.ipynb`.

- среда: `{ENV_ID}`
- шаги обучения: {TRAIN_STEPS}
- сид обучения: {TRAIN_SEED}
- гиперпараметры: n_steps=512, batch_size=128, n_epochs=6, lr=3e-4, ent_coef=0.01, gamma=0.99, net_arch=[128, 128], CPU
- наблюдение: эгоцентрическая карта 7×7, направление, one-hot цвета и типа инструкции; координаты цели не подаются
- действия: 0 left, 1 right, 2 forward; на оценке `deterministic=True`
- веса: `models/ppo_gotolocal_new/ppo_gotolocal_new.zip`
- оценка после обучения на сидах {EVAL_SEEDS[0]}–{EVAL_SEEDS[-1]} (не сиды 200–249): успех {eval_stats['successes']}/{eval_stats['n']} = {eval_stats['success_rate']:.3f}
- время обучения: {train_seconds:.1f} с
- версии: Python {meta['versions']['python']}, torch {meta['versions']['torch']}, stable-baselines3 {meta['versions']['stable_baselines3']}, gymnasium {meta['versions']['gymnasium']}

Числа обучения также записаны в `train_meta.json`.
"""
    (OUT / "NOTE.md").write_text(note, encoding="utf-8")
    print(f"веса {weights}.zip")
    print(f"оценка {eval_stats['successes']}/{eval_stats['n']} success_rate={eval_stats['success_rate']:.3f}")
    print(f"обучение {train_seconds:.1f} с")


if __name__ == "__main__":
    main()
