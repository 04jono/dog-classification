import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from model import build_model
import csv, os, time
from tqdm import tqdm

DATA_DIR = "./Images"
DEVICE   = "cuda"
WORKERS  = 8
BS       = 64
LR       = 1e-3
EPOCHS   = 200
IMG_SIZE     = 224
SAVE_DIR = "./results"
os.makedirs(SAVE_DIR, exist_ok=True)

# Make data split
_full_ds    = ImageFolder(root=DATA_DIR)
NUM_CLASSES = len(_full_ds.classes)
n_train     = int(0.7 * len(_full_ds))
n_val       = len(_full_ds) - n_train
_train_idx, _val_idx = random_split(
    range(len(_full_ds)),
    [n_train, n_val],
    generator=torch.Generator().manual_seed(42)
)
print(f"Dataset: {len(_full_ds)} images | {NUM_CLASSES} classes | {n_train} train | {n_val} val")

MEAN = [0.4761, 0.4518, 0.3910]
STD  = [0.2580, 0.2525, 0.2571]

default_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

augmentation_transform = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.15),
    T.RandomGrayscale(p=0.1),
    T.RandomRotation(25),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

val_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

# Load data
def get_loaders(augmentation):
    tfms     = augmentation_transform if augmentation else default_transform
    train_ds = Subset(ImageFolder(root=DATA_DIR, transform=tfms),     _train_idx)
    val_ds   = Subset(ImageFolder(root=DATA_DIR, transform=val_tfms), _val_idx)
    train_dl = DataLoader(train_ds, batch_size=BS, shuffle=True,
                          num_workers=WORKERS, pin_memory=True,
                          persistent_workers=True)
    val_dl   = DataLoader(val_ds, batch_size=BS, shuffle=False,
                        num_workers=WORKERS, pin_memory=True)
    return train_dl, val_dl


EXPERIMENTS = [
    {
        "name": "original",
        "model": "cnn",
        "augmentation": False,
        "dropout": 0.4,
    },
    {
        "name": "large",
        "model": "large_cnn",
        "augmentation": False,
        "dropout": 0.4,
    },
    {
        "name": "large_augmentation",
        "model": "large_cnn",
        "augmentation": True,
        "dropout": 0.4,
    },
    {
        "name": "large_dropout",
        "model": "cnn",
        "augmentation": False,
        "dropout": 0.6,
    },
    {
        "name": "large_augmentation_dropout",
        "model": "large_cnn",
        "augmentation": True,
        "dropout": 0.6,
    },
    {
        "name": "max_cnn_augmentation",
        "model": "max_cnn",
        "augmentation": True,
        "dropout": 0.6
    }
]

def train_epoch(model, loader, optimizer, scheduler, criterion):
    model.train()
    correct, total, running_loss = 0, 0, 0.0
    for imgs, labels in tqdm(loader, leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
        correct      += (logits.argmax(1) == labels).sum().item()
        total        += labels.size(0)
    return running_loss / len(loader), correct / total

@torch.no_grad()
def validate(model, loader):
    model.eval()
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        correct += (model(imgs).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total

# Driver code

all_results = {}

for exp in EXPERIMENTS:
    print(f"\n{'='*60}\nExperiment: {exp['name']}\n{'='*60}")

    model = build_model(exp["model"], num_classes=NUM_CLASSES, dropout=exp["dropout"]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    train_dl, val_dl = get_loaders(exp["augmentation"])

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = OneCycleLR(optimizer, max_lr=LR, steps_per_epoch=len(train_dl), epochs=EPOCHS, pct_start=0.3)
    log = []

    for epoch in range(EPOCHS):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_dl, optimizer, scheduler, criterion)
        val_acc = validate(model, val_dl)
        elapsed = time.time() - t0

        log.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
        })
        
        print(f"  epoch {epoch+1:3d}/{EPOCHS} | loss={train_loss:.3f} | train={train_acc:.3f} | val={val_acc:.3f} | {elapsed:.1f}s")

    with open(f"{SAVE_DIR}/{exp['name']}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)
    torch.save(model.state_dict(), f"{SAVE_DIR}/{exp['name']}_model.pt")

    best_val = max(r["val_acc"] for r in log)
    all_results[exp["name"]] = best_val
    print(f"\n  Best val acc: {best_val:.4f}")

print("Final Results:")
print("-" * 60)
for name, acc in all_results.items():
    print(f"  {name:30s}: {acc*100:.2f}%")