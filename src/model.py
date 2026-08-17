"""
Enhanced MobileNet for Diabetic Retinopathy Classification
Reference: "Enhancing diabetic retinopathy detection using an optimized MobileNet architecture"
           Biomedical Signal Processing and Control 113 (2026) 109207

Revised implementation notes:
- Keeps the paper-aligned backbone: 256x256 input, Swish, DSConv blocks, 5-class DR grading.
- Adds a paper-closer classifier head:
    GAP -> Dropout -> FC(1024->1024) -> Swish -> FC(1024->5)
- Adds optional scheduler helper and simple EarlyStopping utility.
- Adds predict() / get_probabilities() helpers for inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────
# Swish activation
# ──────────────────────────────────────────────
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


# ──────────────────────────────────────────────
# Depthwise Separable Convolution block
# 3x3 DW Conv → BN → Swish → 1x1 PW Conv → BN → Swish
# ──────────────────────────────────────────────
class DSConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.sw1 = Swish()

        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.sw2 = Swish()

    def forward(self, x):
        x = self.sw1(self.bn1(self.dw(x)))
        x = self.sw2(self.bn2(self.pw(x)))
        return x


# ──────────────────────────────────────────────
# Enhanced MobileNet
# ──────────────────────────────────────────────
class EnhancedMobileNet(nn.Module):
    """
    5-class DR grading: Healthy / Mild / Moderate / Severe / Proliferative
    """

    def __init__(self, num_classes=5, dropout=0.5):
        super().__init__()

        # ── Initial standard conv: 256x256x3 → 128x128x32 ──────────────
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            Swish(),
        )

        # ── DS Conv stages (stride=2 on first block of each stage) ──────
        # Stage 1: x2  →  64x64x64
        self.stage1 = nn.Sequential(
            DSConvBlock(32, 64, stride=2),
            DSConvBlock(64, 64, stride=1),
        )

        # Stage 2: x4  →  32x32x128
        self.stage2 = nn.Sequential(
            DSConvBlock(64, 128, stride=2),
            DSConvBlock(128, 128, stride=1),
            DSConvBlock(128, 128, stride=1),
            DSConvBlock(128, 128, stride=1),
        )

        # Stage 3: x3  →  16x16x256
        self.stage3 = nn.Sequential(
            DSConvBlock(128, 256, stride=2),
            DSConvBlock(256, 256, stride=1),
            DSConvBlock(256, 256, stride=1),
        )

        # Stage 4: x6  →  8x8x512
        self.stage4 = nn.Sequential(
            DSConvBlock(256, 512, stride=2),
            DSConvBlock(512, 512, stride=1),
            DSConvBlock(512, 512, stride=1),
            DSConvBlock(512, 512, stride=1),
            DSConvBlock(512, 512, stride=1),
            DSConvBlock(512, 512, stride=1),
        )

        # Stage 5: x2  →  4x4x1024
        self.stage5 = nn.Sequential(
            DSConvBlock(512, 1024, stride=2),
            DSConvBlock(1024, 1024, stride=1),
        )

        # ── Head ────────────────────────────────────────────────────────
        self.gap = nn.AdaptiveAvgPool2d(1)  # → 1x1x1024
        self.dropout = nn.Dropout(p=dropout)
        self.fc1 = nn.Linear(1024, 1024)
        self.fc1_act = Swish()
        self.fc_out = nn.Linear(1024, num_classes)
        # Softmax is applied externally (CrossEntropyLoss includes log-softmax)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward_features(self, x):
        x = self.init_conv(x)  # 128x128x32
        x = self.stage1(x)     # 64x64x64
        x = self.stage2(x)     # 32x32x128
        x = self.stage3(x)     # 16x16x256
        x = self.stage4(x)     # 8x8x512
        x = self.stage5(x)     # 4x4x1024
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.gap(x)        # 1x1x1024
        x = x.flatten(1)       # 1024
        x = self.dropout(x)
        x = self.fc1_act(self.fc1(x))
        x = self.fc_out(x)     # 5
        return x               # logits (no softmax here)

    @torch.no_grad()
    def get_probabilities(self, x):
        """Inference 시 softmax 확률 반환"""
        self.eval()
        return F.softmax(self.forward(x), dim=1)

    @torch.no_grad()
    def predict(self, x):
        """Inference 시 예측 클래스 인덱스와 확률 반환"""
        self.eval()
        logits = self.forward(x)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        return preds, probs


# ──────────────────────────────────────────────
# Training config
# ──────────────────────────────────────────────
def get_optimizer(model):
    return torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )


def get_scheduler(optimizer):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )


def get_criterion():
    # Sparse categorical cross-entropy = CrossEntropyLoss (PyTorch)
    return nn.CrossEntropyLoss()


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.stop = False

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


# ──────────────────────────────────────────────
# Quick sanity check
# ──────────────────────────────────────────────
if __name__ == "__main__":
    model = EnhancedMobileNet(num_classes=5)
    dummy = torch.randn(2, 3, 256, 256)

    out = model(dummy)
    probs = F.softmax(out, dim=1)

    print(f"Output shape : {out.shape}")
    print(f"Probs sum    : {probs.sum(dim=1)}")

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params : {total_params:,}")
    print(f"Train params : {train_params:,}")
