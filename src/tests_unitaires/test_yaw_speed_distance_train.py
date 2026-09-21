# test_yaw_speed_dist.py
import os
import json
import tempfile
import torch
import pytest
from PIL import Image
from torchvision import transforms

from train_yaw_speed_distance import (
    YawSpeedDistRegressor_ResNet18,
    YawSpeedDistRegressor_MobileNetV2,
    YawSpeedDistRegressor_EfficientNetB0,
    YawSpeedDistRegressor_EfficientNetB1,
    YawSpeedDistRegressor_MobileNetV3Small,
    YawSpeedDistRegressor_ConvNeXtTiny,
    YawSpeedDistRegressor_ConvNeXtSmall,
    YawSpeedDistDataset,
    custom_loss,
    get_model_class,
)


@pytest.mark.parametrize("model_class", [
    YawSpeedDistRegressor_ResNet18,
    YawSpeedDistRegressor_MobileNetV2,
    YawSpeedDistRegressor_EfficientNetB0,
    YawSpeedDistRegressor_EfficientNetB1,
    YawSpeedDistRegressor_MobileNetV3Small,
    YawSpeedDistRegressor_ConvNeXtTiny,
    YawSpeedDistRegressor_ConvNeXtSmall,
])
def test_model_forward_shapes(model_class):
    """Test que chaque modèle sort bien un vecteur de taille 5"""
    model = model_class()
    x = torch.randn(2, 3, 128, 128)  # batch de 2 images RGB
    bbox = torch.randn(2, 4)         # batch de 2 bbox normalisées
    out = model(x, bbox)
    assert out.shape == (2, 5)


def test_custom_loss_output():
    """Test que custom_loss calcule bien une valeur scalaire"""
    pred = torch.randn(4, 5)
    target = torch.randn(4, 5)
    loss = custom_loss(pred, target)
    assert isinstance(loss.item(), float)
    detailed = custom_loss(pred, target, return_details=True)
    assert len(detailed) == 4  # total, yaw, speed, dist


def test_get_model_class_valid_and_invalid():
    """Test que get_model_class renvoie la bonne classe et lève une erreur sinon"""
    assert get_model_class("resnet18") == YawSpeedDistRegressor_ResNet18
    assert get_model_class("mobilenet_v2") == YawSpeedDistRegressor_MobileNetV2
    with pytest.raises(ValueError):
        get_model_class("inexistant")


def test_dataset_tmpdir(tmp_path):
    """Crée un dataset temporaire avec une fausse image et JSON"""
    # Dossier images
    images_dir = tmp_path / "images" / "train"
    images_dir.mkdir(parents=True)
    img_path = images_dir / "img1.png"

    # Générer une image RGB factice
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(img_path)

    # JSON factice
    json_path = tmp_path / "dataset.json"
    fake_data = [{
        "image": "img1.png",
        "bbox": [0.1, 0.1, 0.2, 0.2],  # x, y, w, h normalisés
        "yaw": 0.5,
        "vx": 1.0,
        "vy": -1.0,
        "distance": 5.0
    }]

    with open(json_path, "w") as f:
        json.dump(fake_data, f)

    dataset = YawSpeedDistDataset(str(json_path),str(tmp_path), split="train")
    img, bbox, target = dataset[0]

    assert img.shape[0] == 3  # RGB
    assert bbox.shape == (4,)
    assert target.shape == (5,)
