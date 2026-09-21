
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
# ----------------------------

class YawSpeedRegressor_img_ResNet18(nn.Module):
    """
    Modèle de régression pour prédire l'orientation (yaw) et la vitesse (vx, vy) à partir d'une image,
    basé sur le backbone ResNet18 pré-entraîné.

    Architecture :
    - Backbone : ResNet18 sans la couche fully connected finale
    - MLP : 3 couches linéaires avec ReLU, sortie 4 valeurs [sin(yaw), cos(yaw), vx, vy]

    Méthodes :
    forward(x) : passe une image en entrée et renvoie les prédictions.
    """
    def __init__(self):
        super().__init__()
        resnet = resnet18(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # output: [B, 512, 1, 1]
        self.mlp = nn.Sequential(
            nn.Flatten(),  # [B, 512]
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)  # sin(yaw), cos(yaw), vx, vy
        )

    def forward(self, x):
        """
        Passage avant (forward pass) du réseau.

        Args:
            x (torch.Tensor): Batch d'images, shape [B, 3, H, W]

        Returns:
            torch.Tensor: Prédictions, shape [B, 4]
        """
        x = self.backbone(x)
        return self.mlp(x)
    
class YawSpeedRegressor_img_MobileNetV2(nn.Module):
    """
    Modèle de régression pour prédire l'orientation (yaw) et la vitesse (vx, vy) à partir d'une image,
    basé sur le backbone MobileNetV2 pré-entraîné.

    Architecture :
    - Backbone : ResNet18 sans la couche fully connected finale
    - MLP : 3 couches linéaires avec ReLU, sortie 4 valeurs [sin(yaw), cos(yaw), vx, vy]

    Méthodes :
    forward(x) : passe une image en entrée et renvoie les prédictions.
    """
    def __init__(self):
        super().__init__()
        mobilenet = mobilenet_v2(pretrained=True)
        self.backbone = mobilenet.features  # [B, 1280, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # [B, 1280, 1, 1]
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        """
        Passage avant (forward pass) du réseau.

        Args:
            x (torch.Tensor): Batch d'images, shape [B, 3, H, W]

        Returns:
            torch.Tensor: Prédictions, shape [B, 4]
        """
        x = self.pool(self.backbone(x))
        return self.mlp(x)
    
class YawSpeedRegressor_img_EfficientNetB0(nn.Module):
    """
    Modèle de régression pour prédire l'orientation (yaw) et la vitesse (vx, vy) à partir d'une image,
    basé sur le backbone EfficientNetB0 pré-entraîné.

    Architecture :
    - Backbone : ResNet18 sans la couche fully connected finale
    - MLP : 3 couches linéaires avec ReLU, sortie 4 valeurs [sin(yaw), cos(yaw), vx, vy]

    Méthodes :
    forward(x) : passe une image en entrée et renvoie les prédictions.
    """
    def __init__(self):
        super().__init__()
        model = efficientnet_b0(pretrained=True)
        self.backbone = model.features  # [B, 1280, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        """
        Passage avant (forward pass) du réseau.

        Args:
            x (torch.Tensor): Batch d'images, shape [B, 3, H, W]

        Returns:
            torch.Tensor: Prédictions, shape [B, 4]
        """
        x = self.pool(self.backbone(x))
        return self.mlp(x)
    
class YawSpeedRegressor_img_ConvNeXtTiny(nn.Module):
    """
    Modèle de régression pour prédire l'orientation (yaw) et la vitesse (vx, vy) à partir d'une image,
    basé sur le backbone ConvNeXtTiny pré-entraîné.

    Architecture :
    - Backbone : ResNet18 sans la couche fully connected finale
    - MLP : 3 couches linéaires avec ReLU, sortie 4 valeurs [sin(yaw), cos(yaw), vx, vy]

    Méthodes :
    forward(x) : passe une image en entrée et renvoie les prédictions.
    """
    def __init__(self):
        super().__init__()
        model = convnext_tiny(pretrained=True)
        self.backbone = model.features  # [B, 768, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        """
        Passage avant (forward pass) du réseau.

        Args:
            x (torch.Tensor): Batch d'images, shape [B, 3, H, W]

        Returns:
            torch.Tensor: Prédictions, shape [B, 4]
        """
        x = self.pool(self.backbone(x))
        return self.mlp(x)
    
class YawSpeedRegressor_img_ConvNeXtSmall(nn.Module):
    """
    Modèle de régression pour prédire l'orientation (yaw) et la vitesse (vx, vy) à partir d'une image,
    basé sur le backbone ConvNeXtSmall pré-entraîné.

    Architecture :
    - Backbone : ResNet18 sans la couche fully connected finale
    - MLP : 3 couches linéaires avec ReLU, sortie 4 valeurs [sin(yaw), cos(yaw), vx, vy]

    Méthodes :
    forward(x) : passe une image en entrée et renvoie les prédictions.
    """
    def __init__(self):
        super().__init__()
        model = convnext_small(pretrained=True)
        self.backbone = model.features  # [B, 768, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)  # sin(yaw), cos(yaw), vx, vy
        )

    def forward(self, x):
        """
        Passage avant (forward pass) du réseau.

        Args:
            x (torch.Tensor): Batch d'images, shape [B, 3, H, W]

        Returns:
            torch.Tensor: Prédictions, shape [B, 4]
        """
        x = self.pool(self.backbone(x))
        return self.mlp(x)


class YawSpeedRegressor_img_MobileNetV3Small(nn.Module):
    """
    Modèle de régression pour prédire l'orientation (yaw) et la vitesse (vx, vy) à partir d'une image,
    basé sur le backbone MobileNetV3Small pré-entraîné.

    Architecture :
    - Backbone : ResNet18 sans la couche fully connected finale
    - MLP : 3 couches linéaires avec ReLU, sortie 4 valeurs [sin(yaw), cos(yaw), vx, vy]

    Méthodes :
    forward(x) : passe une image en entrée et renvoie les prédictions.
    """
    def __init__(self):
        super().__init__()
        model = mobilenet_v3_small(pretrained=True)
        self.backbone = model.features  # [B, 576, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        """
        Passage avant (forward pass) du réseau.

        Args:
            x (torch.Tensor): Batch d'images, shape [B, 3, H, W]

        Returns:
            torch.Tensor: Prédictions, shape [B, 4]
        """
        x = self.pool(self.backbone(x))
        return self.mlp(x)


class YawSpeedRegressor_img_EfficientNetB1(nn.Module):
    """
    Modèle de régression pour prédire l'orientation (yaw) et la vitesse (vx, vy) à partir d'une image,
    basé sur le backbone EfficientNetB1 pré-entraîné.

    Architecture :
    - Backbone : ResNet18 sans la couche fully connected finale
    - MLP : 3 couches linéaires avec ReLU, sortie 4 valeurs [sin(yaw), cos(yaw), vx, vy]

    Méthodes :
    forward(x) : passe une image en entrée et renvoie les prédictions.
    """
    def __init__(self):
        super().__init__()
        model = efficientnet_b1(pretrained=True)
        self.backbone = model.features  # [B, 1280, H, W]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )

    def forward(self, x):
        """
        Passage avant (forward pass) du réseau.

        Args:
            x (torch.Tensor): Batch d'images, shape [B, 3, H, W]

        Returns:
            torch.Tensor: Prédictions, shape [B, 4]
        """
        x = self.pool(self.backbone(x))
        return self.mlp(x)
