import torch
import torch.nn as nn
from torchvision.models import (
    resnet18, mobilenet_v2, efficientnet_b0, efficientnet_b1,
    mobilenet_v3_small, convnext_tiny, convnext_small
)

def make_bbox_mlp():
    """
    Crée un petit MLP pour encoder les coordonnées normalisées de la bbox.

    Returns:
        nn.Sequential: Module PyTorch transformant un vecteur 4D (x_c, y_c, w, h)
                       en un vecteur de 32 dimensions.
    """
    return nn.Sequential(
        nn.Linear(4, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
    )

class YawSpeedDistRegressor_ResNet18(nn.Module):
    """
    Régression Yaw/Speed/Distance avec backbone ResNet18.

    Combinaison des features extraites de l'image et d'un MLP sur la bbox
    pour prédire : sin(yaw), cos(yaw), vitesses vx et vy et la distance
    """

    def __init__(self):
        super().__init__()
        resnet = resnet18(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.pool = nn.Identity()
        self.bbox_mlp = make_bbox_mlp()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 + 32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, x, bbox):
        """
        Args:
            x (torch.Tensor): Batch d'images [B, 3, H, W]
            bbox (torch.Tensor): Bbox normalisée [B, 4]

        Returns:
            torch.Tensor: Prédictions [B, 5] → (sin_yaw, cos_yaw, vx, vy, distance)
        """
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        return self.mlp(torch.cat([feat, bbox_feat], dim=1))

class YawSpeedDistRegressor_MobileNetV2(nn.Module):
    """
    Régression Yaw/Speed/Distance avec backbone MobileNetV2.
    """

    def __init__(self):
        super().__init__()
        mobilenet = mobilenet_v2(pretrained=True)
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = make_bbox_mlp()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280 + 32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, x, bbox):
        """
        Args:
            x (torch.Tensor): Batch d'images [B, 3, H, W]
            bbox (torch.Tensor): Bbox normalisée [B, 4]

        Returns:
            torch.Tensor: Prédictions [B, 5] → (sin_yaw, cos_yaw, vx, vy, distance)
        """
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        return self.mlp(torch.cat([feat, bbox_feat], dim=1))


class YawSpeedDistRegressor_EfficientNetB0(nn.Module):
    """
    Régression Yaw/Speed/Distance avec backbone EfficientNetB0.
    """

    def __init__(self):
        super().__init__()
        model = efficientnet_b0(pretrained=True)
        self.backbone = model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = make_bbox_mlp()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280 + 32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        return self.mlp(torch.cat([feat, bbox_feat], dim=1))


class YawSpeedDistRegressor_EfficientNetB1(nn.Module):
    """
    Régression Yaw/Speed/Distance avec backbone EfficientNetB1.
    """

    def __init__(self):
        super().__init__()
        model = efficientnet_b1(pretrained=True)
        self.backbone = model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = make_bbox_mlp()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280 + 32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        return self.mlp(torch.cat([feat, bbox_feat], dim=1))


class YawSpeedDistRegressor_MobileNetV3Small(nn.Module):
    """
    Régression Yaw/Speed/Distance avec backbone MobileNetV3-Small.
    """

    def __init__(self):
        super().__init__()
        mobilenet = mobilenet_v3_small(pretrained=True)
        self.backbone = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = make_bbox_mlp()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576 + 32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        return self.mlp(torch.cat([feat, bbox_feat], dim=1))


class YawSpeedDistRegressor_ConvNeXtTiny(nn.Module):
    """
    Régression Yaw/Speed/Distance avec backbone ConvNeXt-Tiny.
    """

    def __init__(self):
        super().__init__()
        model = convnext_tiny(pretrained=True)
        self.backbone = model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = make_bbox_mlp()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768 + 32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        return self.mlp(torch.cat([feat, bbox_feat], dim=1))


class YawSpeedDistRegressor_ConvNeXtSmall(nn.Module):
    """
    Régression Yaw/Speed/Distance avec backbone ConvNeXt-Small.
    """

    def __init__(self):
        super().__init__()
        model = convnext_small(pretrained=True)
        self.backbone = model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bbox_mlp = make_bbox_mlp()
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768 + 32, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, x, bbox):
        feat = self.pool(self.backbone(x)).flatten(1)
        bbox_feat = self.bbox_mlp(bbox)
        return self.mlp(torch.cat([feat, bbox_feat], dim=1))
