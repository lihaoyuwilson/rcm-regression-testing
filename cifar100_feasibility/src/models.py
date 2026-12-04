"""CIFAR ResNet-18 (3x3 stem, stride 1, no max-pool) and head expansion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class CIFARResNet18(nn.Module):
    """ResNet-18, CIFAR variant: 3x3 conv stem, stride 1, no max-pool.
    Exposes `penultimate_dim` (512) and a `features()` method for the
    512-d penultimate representation used by extract.py."""

    def __init__(self, num_classes: int = 90):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.penultimate_dim = 512
        self.fc = nn.Linear(self.penultimate_dim, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1)
        return out.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x))


def build_model(num_classes: int = 90) -> CIFARResNet18:
    return CIFARResNet18(num_classes=num_classes)


@torch.no_grad()
def expand_head(model: CIFARResNet18, old_classes: int = 90, new_total: int = 100) -> CIFARResNet18:
    """Replace model.fc with a new Linear(512, new_total); copy the old
    `old_classes` rows of weight/bias, default-init the rest."""
    old_fc = model.fc
    new_fc = nn.Linear(model.penultimate_dim, new_total)
    new_fc.weight[:old_classes].copy_(old_fc.weight[:old_classes])
    new_fc.bias[:old_classes].copy_(old_fc.bias[:old_classes])
    model.fc = new_fc
    return model
