import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv + Batch norm + ReLU"""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                      padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class DogNetCNNMax(nn.Module):
    def __init__(self, num_classes=120, dropout=0.4):
        super().__init__()

        self.stage0 = nn.Sequential(
            ConvBlock(3,   32, kernel_size=3, stride=2, padding=1),
            ConvBlock(32,  32, kernel_size=3, stride=1, padding=1),
            ConvBlock(32,  64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        self.stage1 = self._make_stage(in_ch=64,   out_ch=128,  num_blocks=2, stride=1)
        self.drop1   = nn.Dropout2d(p=0.1)
        self.stage2 = self._make_stage(in_ch=128,  out_ch=256,  num_blocks=3, stride=2)
        self.drop2   = nn.Dropout2d(p=0.2)
        self.stage3 = self._make_stage(in_ch=256,  out_ch=512,  num_blocks=4, stride=2)
        self.drop3   = nn.Dropout2d(p=0.3)
        self.stage4 = self._make_stage(in_ch=512,  out_ch=1024, num_blocks=3, stride=2)
        self.drop4   = nn.Dropout2d(p=0.3)
        self.stage5 = self._make_stage(in_ch=1024, out_ch=1024, num_blocks=2, stride=2)

        self.pool    = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(1024, num_classes)

    def _make_stage(self, in_ch, out_ch, num_blocks, stride):
        blocks = [ConvBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks * 2):
            blocks.append(ConvBlock(out_ch, out_ch))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stage0(x) #64 x 56 x 56
        x = self.stage1(x) # 128 x 56 x 56
        x = self.stage2(x) # 256 x 28 x 28
        x = self.stage3(x) # 512 x 14 x 14
        x = self.stage4(x) # 1024 x 7 x 7
        x = self.stage5(x) # 1024 x 3 x 3
        x = self.pool(x) # 1024 x 1 x 1
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


class DogNetCNNLarge(nn.Module):
    
    def __init__(self, num_classes=120, dropout=0.4):
        super().__init__()
        
        self.stage0 = nn.Sequential(
            ConvBlock(3,  32, kernel_size=3, stride=2, padding=1),
            ConvBlock(32, 32, kernel_size=3, stride=1, padding=1),
            ConvBlock(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        self.stage1 = self._make_stage(in_ch=64,  out_ch=64,  num_blocks=2, stride=1)
        self.stage2 = self._make_stage(in_ch=64,  out_ch=128, num_blocks=2, stride=2)
        self.stage3 = self._make_stage(in_ch=128, out_ch=256, num_blocks=2, stride=2)
        self.stage4 = self._make_stage(in_ch=256, out_ch=512, num_blocks=2, stride=2)

        self.pool    = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(512, num_classes)

    def _make_stage(self, in_ch, out_ch, num_blocks, stride):
        # Conv block to increase number of channels and implement stride
        # then same channels in and out for remaining blocks
        blocks = [ConvBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks * 2):
            blocks.append(ConvBlock(out_ch, out_ch))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stage0(x) # 64 x 56 x 56
        x = self.stage1(x) # 64 x 56 x 56
        x = self.stage2(x) # 128 x 28 x 28
        x = self.stage3(x) # 256 x 14 x 14
        x = self.stage4(x) # 512 x 7 x 7
        x = self.pool(x)   # 512 x 1 x 1
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


class DogNetCNN(nn.Module):

    def __init__(self, num_classes=120, dropout=0.4):
        super().__init__()
        
        # Downsample to 32 x 56 x 56 with stride and max pooling
        self.stage0 = nn.Sequential(
            ConvBlock(3,  16, kernel_size=3, stride=2, padding=1),
            ConvBlock(16, 16, kernel_size=3, stride=1, padding=1),
            ConvBlock(16, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        self.stage1 = self._make_stage(in_ch=32,  out_ch=32,  num_blocks=2, stride=1)
        self.stage2 = self._make_stage(in_ch=32,  out_ch=64,  num_blocks=2, stride=2)
        self.stage3 = self._make_stage(in_ch=64,  out_ch=128, num_blocks=2, stride=2)
        self.stage4 = self._make_stage(in_ch=128, out_ch=256, num_blocks=2, stride=2)

        self.pool    = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(256, num_classes)

    def _make_stage(self, in_ch, out_ch, num_blocks, stride):
        # Conv block to increase number of channels and implement stride
        # then same channels in and out for remaining blocks
        blocks = [ConvBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks * 2):
            blocks.append(ConvBlock(out_ch, out_ch))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.stage0(x) # 32 x 56 x 56
        x = self.stage1(x) # 32 x 56 x 56
        x = self.stage2(x) # 64 x 28 x 28
        x = self.stage3(x) # 128 x 14 x 14
        x = self.stage4(x) # 256 x 7 x 7
        x = self.pool(x) # 256 x 1 x 1
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


def build_model(name, num_classes=120, dropout=0.4):
    models = {
        "cnn":       DogNetCNN,
        "large_cnn": DogNetCNNLarge,
        "max_cnn": DogNetCNNMax
    }
    return models[name](num_classes=num_classes, dropout=dropout)