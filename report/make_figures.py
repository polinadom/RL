"""Копирует карты маршрутов и строит график FDR по человеческим меткам. Метки и CSV результатов не меняет."""
import csv
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

COPIES = {
    "n015.png": ROOT / "annotation" / "new_routes" / "maps" / "n015.png",
    "n004.png": ROOT / "annotation" / "new_routes" / "maps" / "n004.png",
    "n008.png": ROOT / "annotation" / "new_routes" / "maps" / "n008.png",
    "n013.png": ROOT / "annotation" / "new_routes" / "maps" / "n013.png",
    "n097.png": ROOT / "annotation" / "new_routes" / "maps" / "n097.png",
    "n038.png": ROOT / "annotation" / "new_routes" / "maps" / "n038.png",
    "p025.png": ROOT / "annotation" / "new_routes_ppo" / "maps" / "p025.png",
    "p021.png": ROOT / "annotation" / "new_routes_ppo" / "maps" / "p021.png",
    "p011.png": ROOT / "annotation" / "new_routes_ppo" / "maps" / "p011.png",
    "ep41.png": ROOT / "audit" / "maps" / "ep41.png",
}
for name, src in COPIES.items():
    shutil.copy2(src, FIG / name)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, rule):
    row = next(r for r in rows if r["group"] == "all" and r["rule"] == rule)
    return float(row["fdr"]), float(row["fdr_lo"]), float(row["fdr_hi"])


font_manager.fontManager.addfont(r"C:\Windows\Fonts\arial.ttf")
plt.rcParams["font.family"] = "Arial"

n_rows = read_csv(ROOT / "results" / "new_routes_human.csv")
p_rows = read_csv(ROOT / "results" / "new_routes_ppo_human.csv")
rules = ["E0", "E2", "raw+E2", "kalman+E2"]
labels = ["E0\nуспех среды", "E2\nнет возврата", "raw+E2", "Калман+E2"]

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
for ax, rows, title in (
    (axes[0], n_rows, "n001–n100, random и sweep"),
    (axes[1], p_rows, "p001–p050, новый PPO"),
):
    xs = range(len(rules))
    vals, yerr_lo, yerr_hi = [], [], []
    for rule in rules:
        fdr, lo, hi = pick(rows, rule)
        vals.append(fdr)
        yerr_lo.append(fdr - lo)
        yerr_hi.append(hi - fdr)
    colors = ["#c44e52", "#4c72b0", "#4c72b0", "#4c72b0"]
    ax.bar(xs, vals, color=colors, width=0.72, zorder=2)
    ax.errorbar(xs, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#333333", capsize=3, zorder=3)
    ax.axhline(0.10, color="#888888", ls="--", lw=1, label="порог 10%")
    ax.set_xticks(list(xs), labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("FDR")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.03, f"{v:.1%}", ha="center", va="bottom", fontsize=8)
axes[1].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fdr_human.png", dpi=160)
print("figures written to", FIG)
