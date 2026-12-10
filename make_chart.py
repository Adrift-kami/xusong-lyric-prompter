"""生成 README 用的对比图：train loss（折线）vs 人读可用率（柱）。

数据来源：out_xs_e4/checkpoint-*/trainer_state.json 的 last_loss；可用条数来自
对比实验-记录.md（同一 prompt 每 checkpoint 出 5 条，人读；run1 是 10 条）。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "assets")
os.makedirs(OUT, exist_ok=True)

# 中文字体
for cand in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(cand):
        font_manager.fontManager.addfont(cand)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=cand).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

# ---- 数据 ----
epochs = [1, 2, 3, 4, 8]
loss = [2.671, 2.1512, 1.6931, 1.6492, 0.4261]
usable_pct = [10, 40, 20, 10, 30]          # 0.5/5, 2/5, 1/5, 0.5/5, 3/10
usable_txt = ["0.5/5", "2/5", "1/5", "0.5/5", "3/10"]

fig, ax1 = plt.subplots(figsize=(9.2, 5.2), dpi=160)
fig.patch.set_facecolor("#fbfbfd")
ax1.set_facecolor("#fbfbfd")

BAR = "#8fb8de"
BAR_HI = "#2f6fb2"
LINE = "#c94f4f"
GRID = "#dcdce4"

# 柱：可用率
bars = ax1.bar([str(e) for e in epochs], usable_pct, width=0.52, color=BAR, zorder=2)
bars[1].set_color(BAR_HI)
for b, t in zip(bars, usable_txt):
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, t,
             ha="center", va="bottom", fontsize=10.5,
             color="#1c3f66" if b is bars[1] else "#4a5a6a",
             fontweight="bold" if b is bars[1] else "normal", zorder=4)

ax1.set_xlabel("训练轮次（epoch）", fontsize=11.5, labelpad=8)
ax1.set_ylabel("人读可用率（%）", fontsize=11.5, color="#3d6a99", labelpad=8)
ax1.set_ylim(0, 52)
ax1.tick_params(axis="y", colors="#3d6a99", labelsize=10)
ax1.tick_params(axis="x", labelsize=11)
ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax1.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
for s in ("top", "right", "left", "bottom"):
    ax1.spines[s].set_visible(False)

# 折线：loss
ax2 = ax1.twinx()
ax2.plot([str(e) for e in epochs], loss, color=LINE, marker="o", markersize=7,
         linewidth=2.4, markerfacecolor="white", markeredgewidth=2.2, zorder=3)
offsets = {1: (0, 12), 2: (-40, -2), 3: (0, 12), 4: (0, 12), 8: (0, 12)}
for e, l in zip(epochs, loss):
    ax2.annotate(f"{l:.2f}", (str(e), l), textcoords="offset points", xytext=offsets[e],
                 ha="center", fontsize=9.5, color=LINE, zorder=5)
ax2.set_ylabel("训练 loss（越低越「会背」）", fontsize=11.5, color=LINE, labelpad=12)
ax2.set_ylim(0, 3.1)
ax2.tick_params(axis="y", colors=LINE, labelsize=10)
for s in ("top", "right", "left", "bottom"):
    ax2.spines[s].set_visible(False)

# 标注
ax1.annotate("最优：epoch 2", xy=(1, 40), xytext=(1.55, 47),
             fontsize=11, color=BAR_HI, fontweight="bold",
             arrowprops=dict(arrowstyle="->", color=BAR_HI, lw=1.6))
ax1.annotate("loss 最低，但开始整首复读《小苹果》",
             xy=(4, 30), xytext=(2.35, 20.5), fontsize=10, color="#7a6a55",
             arrowprops=dict(arrowstyle="->", color="#a08c6a", lw=1.3, ls="--"))

ax1.set_title("许嵩歌词提词器：loss 一路降到 0.43，可用率却在第 2 轮见顶",
              fontsize=14.5, pad=16, color="#1f2b38")
fig.text(0.5, 0.015,
         "柱＝同一 prompt 各出 5 条（run1 为 10 条）后人读可用的比例　｜　"
         "线＝out_xs_e4 各 checkpoint 的 last_loss；run1 为 out_xusong/checkpoint-112",
         ha="center", fontsize=8.8, color="#7b8794")

plt.tight_layout(rect=(0, 0.045, 1, 1))
png = os.path.join(OUT, "loss-vs-usable.png")
plt.savefig(png, facecolor=fig.get_facecolor(), bbox_inches="tight")
print("saved:", png, os.path.getsize(png), "bytes")

# 数据留档，便于复核
with open(os.path.join(OUT, "chart-data.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump({"epochs": epochs, "loss": loss, "usable_pct": usable_pct, "usable_raw": usable_txt},
              f, ensure_ascii=False, indent=1)
