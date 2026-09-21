
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import resnet18
from torchvision.models import mobilenet_v2
from torchvision.models import efficientnet_b0
from torchvision.models import convnext_tiny

from torchvision.models import convnext_small
from torchvision.models import mobilenet_v3_small
from torchvision.models import efficientnet_b1
# ----------------------------
# 1. Modèles CNN
# ----
class YawSpeedRegressor_ResNet18(nn.Module):
    """
    Modèle de régression yaw/vitesse basé sur ResNet18.

    Architecture:
        - Backbone: ResNet18 pré-entraîné, sortie [B, 512]
        - Pooling: Identity (sortie déjà 1x1)
        - Bbox MLP: 4 -> 32 -> 32
        - Head MLP: 512+32 -> 256 -> 128 -> 4
          (sortie: sin(yaw), cos(yaw), vx, vy)

    Args:
        x (torch.Tensor): Image batch [B, 3, H, W]
        bbox (torch.Tensor): Boîte normalisée [B, 4]

    Returns:
        torch.Tensor: [B, 4] avec sin(yaw), cos(yaw), vx, vy
    """
    def __init__(self):
        super().__init__()
        resnet = resnet18(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # [B, 512, 1, 1]
        self.pool = nn.Identity()  # déjà en sortie 1x1
        self.bbox_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),  # [B, 512]
            nn.Linear(512 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),  # sin(yaw), cos(yaw), vx, vy
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)  # [B, 512]
        bbox_feat = self.bbox_mlp(bbox)                 # [B, 32]
        combined = torch.cat([feat, bbox_feat], dim=1) # [B, 544]
        return self.mlp(combined)

class YawSpeedRegressor_MobileNetV2(nn.Module):
    """
    Modèle de régression yaw/vitesse basé sur MobileNetV2.

    Architecture:
        - Backbone: MobileNetV2.features [B, 1280, H, W]
        - Pooling: AdaptiveAvgPool2d(1,1)
        - Bbox MLP: 4 -> 32 -> 32
        - Head MLP: 1280+32 -> 256 -> 128 -> 4
          (sortie: sin(yaw), cos(yaw), vx, vy)
    """
    def __init__(self):
        super().__init__()
        mobilenet = mobilenet_v2(pretrained=True)
        self.backbone = mobilenet.features  # [B, 1280, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)  # [B, 1280]
        bbox_feat = self.bbox_mlp(bbox)                 # [B, 32]
        combined = torch.cat([feat, bbox_feat], dim=1) # [B, 1312]
        return self.mlp(combined)


class YawSpeedRegressor_EfficientNetB0(nn.Module):
    """
    Modèle de régression yaw/vitesse basé sur EfficientNetB0.

    Architecture:
        - Backbone: EfficientNetB0.features [B, 1280, H, W]
        - Pooling: AdaptiveAvgPool2d(1,1)
        - Bbox MLP: 4 -> 32 -> 32
        - Head MLP: 1280+32 -> 256 -> 128 -> 4
          (sortie: sin(yaw), cos(yaw), vx, vy)
    """
    def __init__(self):
        super().__init__()
        model = efficientnet_b0(pretrained=True)
        self.backbone = model.features  # [B, 1280, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)  # [B, 1280]
        bbox_feat = self.bbox_mlp(bbox)
        combined = torch.cat([feat, bbox_feat], dim=1)
        return self.mlp(combined)


class YawSpeedRegressor_ConvNeXtTiny(nn.Module):
    """
    Modèle de régression yaw/vitesse basé sur ConvNeXt Tiny.

    Architecture:
        - Backbone: ConvNeXtTiny.features [B, 768, H, W]
        - Pooling: AdaptiveAvgPool2d(1,1)
        - Bbox MLP: 4 -> 32 -> 32
        - Head MLP: 768+32 -> 256 -> 128 -> 4
          (sortie: sin(yaw), cos(yaw), vx, vy)
    """
    def __init__(self):
        super().__init__()
        model = convnext_tiny(pretrained=True)
        self.backbone = model.features  # [B, 768, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        combined = torch.cat([feat, bbox_feat], dim=1)
        return self.mlp(combined)


class YawSpeedRegressor_ConvNeXtSmall(nn.Module):
    """
    Modèle de régression yaw/vitesse basé sur ConvNeXt Small.

    Architecture:
        - Backbone: ConvNeXtSmall.features [B, 768, H, W]
        - Pooling: AdaptiveAvgPool2d(1,1)
        - Bbox MLP: 4 -> 32 -> 32
        - Head MLP: 768+32 -> 256 -> 128 -> 4
          (sortie: sin(yaw), cos(yaw), vx, vy)
    """
    def __init__(self):
        super().__init__()
        model = convnext_small(pretrained=True)
        self.backbone = model.features  # [B, 768, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(768 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        combined = torch.cat([feat, bbox_feat], dim=1)
        return self.mlp(combined)


class YawSpeedRegressor_MobileNetV3Small(nn.Module):
    """
    Modèle de régression yaw/vitesse basé sur MobileNetV3 Small.

    Architecture:
        - Backbone: MobileNetV3Small.features [B, 576, H, W]
        - Pooling: AdaptiveAvgPool2d(1,1)
        - Bbox MLP: 4 -> 32 -> 32
        - Head MLP: 576+32 -> 256 -> 128 -> 4
          (sortie: sin(yaw), cos(yaw), vx, vy)
    """
    def __init__(self):
        super().__init__()
        model = mobilenet_v3_small(pretrained=True)
        self.backbone = model.features  # [B, 576, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        combined = torch.cat([feat, bbox_feat], dim=1)
        return self.mlp(combined)


class YawSpeedRegressor_EfficientNetB1(nn.Module):
    """
    Modèle de régression yaw/vitesse basé sur EfficientNetB1.

    Architecture:
        - Backbone: EfficientNetB1.features [B, 1280, H, W]
        - Pooling: AdaptiveAvgPool2d(1,1)
        - Bbox MLP: 4 -> 32 -> 32
        - Head MLP: 1280+32 -> 256 -> 128 -> 4
          (sortie: sin(yaw), cos(yaw), vx, vy)
    """
    def __init__(self):
        super().__init__()
        model = efficientnet_b1(pretrained=True)
        self.backbone = model.features  # [B, 1280, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280 + 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        combined = torch.cat([feat, bbox_feat], dim=1)
        return self.mlp(combined)
