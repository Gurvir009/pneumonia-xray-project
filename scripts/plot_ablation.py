import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

models = ["A: Baseline", "B: CBAM", "C: Fusion",
          "D: Focal", "E: Full"]

accuracy = [89.55, 91.25, 89.23, 89.97, 93.59]
f1 = [92.28, 93.41, 92.05, 92.53, 95.05]
auc = [96.91, 97.53, 97.37, 97.13, 98.53]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(x - width, accuracy, width, label="Accuracy")
bars2 = ax.bar(x, f1, width, label="F1-score")
bars3 = ax.bar(x + width, auc, width, label="AUC")

ax.set_ylabel("Score (%)")
ax.set_xlabel("Model configuration")
ax.set_title("Ablation Study: Performance Comparison")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylim(80, 102)
ax.legend()
ax.grid(axis="y", alpha=0.25)

for bars in [bars1, bars2, bars3]:
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

plt.tight_layout()

output = Path("results/ablation_comparison.png")
plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()

print(f"Saved: {output}")