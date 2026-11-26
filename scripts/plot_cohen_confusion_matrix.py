
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Cohen external dataset predictions
folder = Path("results/cross/cohen")

all_probs = []
y_true = None

# Load predictions from all five E_full seeds
for seed in range(5):

    file = folder / f"E_full_seed{seed}.npz"

    if not file.exists():
        raise FileNotFoundError(f"Missing prediction file: {file}")

    data = np.load(file)

    y = data["y"]
    probs = data["probs"]

    if y_true is None:
        y_true = y
    else:
        assert np.array_equal(y_true, y), (
            "Actual labels differ between seeds!"
        )

    all_probs.append(probs)

    print(f"Loaded seed {seed}: {len(y)} predictions")

# Average probabilities across five seeds
mean_probs = np.mean(all_probs, axis=0)

# Classification threshold = 0.5
y_pred = (mean_probs >= 0.5).astype(int)

# Generate confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\nCohen External Dataset Confusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print(f"\nTrue NORMAL: {tn}")
print(f"Normal predicted as PNEUMONIA: {fp}")
print(f"Pneumonia predicted as NORMAL: {fn}")
print(f"True PNEUMONIA: {tp}")

# Display confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NORMAL", "PNEUMONIA"]
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title(
    "E_full Confusion Matrix - Cohen External Dataset"
)

plt.tight_layout()

# Save image
output = Path("results/confusion_matrix_E_full_Cohen.png")

plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()

print(f"\nSaved successfully: {output}")