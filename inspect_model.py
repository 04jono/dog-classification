from model import build_model
import torch

for name in ["cnn", "large_cnn", "max_cnn"]:
    model  = build_model(name)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name}: {params} params")