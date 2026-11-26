import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

folder = Path("results/ablation/E_full")

all_probs = []
y_true = None

for seed in range(5):
    file = folder / f"seed{seed}" / "preds_test.npz"

    data = np.load(file)

    y = data["y"]
    probs = data["probs"]

    if y_true is None:
        y_true = y
    else:
        assert np.array_equal(y_true, y), "Labels differ between seeds!"

    all_probs.append(probs)

# Average predictions across five seeds
mean_probs = np.mean(all_probs, axis=0)

# Apply threshold of 0.5
y_pred = (mean_probs >= 0.5).astype(int)

# Generate confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NORMAL", "PNEUMONIA"]
)

fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(ax=ax, cmap="Blues", values_format="d")

ax.set_title("E_full Confusion Matrix (5-Seed Averaged Predictions)")

plt.tight_layout()

output = Path("results/confusion_matrix_E_full.png")
plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()

print(f"\nSaved successfully: {output}")