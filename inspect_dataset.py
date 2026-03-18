# Load in entire dataset and calculate mean and std

import torchvision.transforms as T
import torch
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor, Resize, Compose
from torch.utils.data import DataLoader

DATA_DIR = "./Images"

ds = ImageFolder(root=DATA_DIR, transform=Compose([
    Resize((224, 224)),
    ToTensor()
]))
dl = DataLoader(ds, batch_size=64, shuffle=False, pin_memory=True)

all_imgs = []
for imgs, _ in dl:
    all_imgs.append(imgs)
    
# (N, 3, H, W)
all_imgs = torch.cat(all_imgs, dim=0)

print(f"Shape: {all_imgs.shape}")

# (N, 3, H*W)
pixels = all_imgs.view(all_imgs.size(0), 3, -1)

mean = pixels.mean(dim=[0, 2])
std  = pixels.std(dim=[0, 2])

print(f"mean: [{mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f}]")
print(f"std:  [{std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f}]")
