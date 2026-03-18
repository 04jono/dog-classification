import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "./results/large_augmentation_dropout.csv"
SAVE_PATH = "./results/large_augmentation_dropout.png"

df = pd.read_csv(CSV_PATH)

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(df["epoch"], df["train_acc"] * 100, label="Train Accuracy", color="steelblue")
ax.plot(df["epoch"], df["val_acc"] * 100, label="Val Accuracy",   color="red")

ax.set_title("11 M - Train vs Validation Accuracy", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch")
ax.set_ylabel("Accuracy (%)")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=150)
print(f"Saved to {SAVE_PATH}")
plt.show()