import pytest
import torch
from PIL import Image
import os
import math
import tempfile
import json
import src.archives.inferences_cropped.train_yaw_speed_cropped as train_yaw_speed

@pytest.fixture(scope="module")
def device():
    """
    Fixture pytest fournissant le device PyTorch pour les tests.

    Returns:
        torch.device: Device CPU utilisé pour les tests.
    """
    return torch.device("cpu")


@pytest.fixture
def temp_dataset_dir():
    """
    Fixture pytest créant un dossier temporaire avec une image dummy et une annotation JSON.

    Le dossier contient :
    - Un sous-dossier "images/train" avec une image PNG rouge 200x200.
    - Un fichier "train.json" contenant une annotation pour l'image avec bbox, yaw, vx, vy.

    Yields:
        tuple: (chemin_du_dossier_temporaire, chemin_du_fichier_json_d_annotations)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir = os.path.join(tmpdir, "images/train")
        os.makedirs(images_dir, exist_ok=True)

        # Image dummy
        img_path = os.path.join(images_dir, "test_img.png")
        Image.new("RGB", (200, 200), color="red").save(img_path)

        # JSON annotation
        annotation = [{
            "image": "test_img.png",
            "bbox": [10, 10, 50, 50],
            "yaw": 0.5,
            "vx": 1.0,
            "vy": 2.0
        }]
        json_path = os.path.join(tmpdir, "train.json")
        with open(json_path, "w") as f:
            json.dump(annotation, f)

        yield tmpdir, json_path


def test_resnet18_forward(device):
    """
    Teste la passe avant du modèle YawSpeedRegressor_ResNet18.

    Vérifie que la sortie a la bonne forme (batch_size, 4).

    Args:
        device (torch.device): Device CPU pour effectuer le test.
    """
    model = train_yaw_speed.YawSpeedRegressor_img_ResNet18().to(device)
    dummy_input = torch.randn(2, 3, 128, 128).to(device)
    output = model(dummy_input)
    assert output.shape == (2, 4)


@pytest.mark.parametrize("model_name", [
    "resnet18",
    "mobilenet_v2",
    "efficientnet_b0",
    "convnext_tiny",
    "convnext_small",
    "mobilenet_v3_small",
    "efficientnet_b1"
])
def test_all_models_forward_shape(model_name, device):
    """
    Teste la forme de sortie de tous les modèles listés.

    Args:
        model_name (str): Nom du modèle à tester.
        device (torch.device): Device pour l'exécution.
    """
    model_cls = train_yaw_speed.get_model_class_img(model_name)
    model = model_cls().to(device)
    dummy_input = torch.randn(1, 3, 128, 128).to(device)
    output = model(dummy_input)
    assert output.shape == (1, 4)


def test_dataset_len_and_getitem(temp_dataset_dir):
    """
    Teste la longueur du dataset et la méthode __getitem__.

    Vérifie que l'image et la cible retournées sont des tenseurs avec les bonnes dimensions,
    et que les valeurs sin(yaw) et cos(yaw) sont calculées correctement.

    Args:
        temp_dataset_dir (tuple): Fixture retournant (dossier_temp, chemin_json).
    """
    tmpdir, json_path = temp_dataset_dir
    dataset = train_yaw_speed.YawSpeedDataset_img(tmpdir, json_path, "train")

    assert len(dataset) == 1
    img, target = dataset[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape[0] == 3
    assert img.shape[1] == 128
    assert img.shape[2] == 128

    assert isinstance(target, torch.Tensor)
    assert target.shape[0] == 4

    # Vérifier sin(yaw) et cos(yaw)
    yaw = 0.5
    assert abs(target[0].item() - math.sin(yaw)) < 1e-4
    assert abs(target[1].item() - math.cos(yaw)) < 1e-4


def test_custom_loss():
    """
    Teste la fonction custom_loss avec deux tenseurs prédiction et cible identiques et différents.

    Vérifie que la perte est nulle si prédiction == cible,
    et strictement positive sinon.
    """
    pred = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float32)
    target = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float32)
    loss = train_yaw_speed.custom_loss_img(pred, target)
    assert abs(loss.item()) < 1e-6

    pred2 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    loss2 = train_yaw_speed.custom_loss_img(pred2, target)
    assert loss2.item() > 0


@pytest.fixture
def train_val_setup(temp_dataset_dir, device):
    """
    Fixture préparant un modèle ResNet18 et un DataLoader sur le dataset temporaire pour entraînement et validation.

    Args:
        temp_dataset_dir (tuple): Fixture du dataset temporaire.
        device (torch.device): Device pour exécuter le modèle.

    Returns:
        tuple: (modèle, dataloader)
    """
    tmpdir, json_path = temp_dataset_dir
    dataset = train_yaw_speed.YawSpeedDataset_img(tmpdir, json_path, "train")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1)
    model = train_yaw_speed.get_model_class_img("resnet18")().to(device)
    return model, dataloader


def test_train_one_epoch_runs(train_val_setup, device):
    """
    Teste que la fonction train_one_epoch s'exécute sans erreur et retourne une loss float.

    Args:
        train_val_setup (tuple): Fixture retournant (modèle, dataloader).
        device (torch.device): Device pour exécuter l'entraînement.
    """
    model, dataloader = train_val_setup
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = train_yaw_speed.train_one_epoch_img(model, dataloader, optimizer, device)
    assert isinstance(loss, float)


def test_validate_runs(train_val_setup, device):
    """
    Teste que la fonction validate s'exécute sans erreur et retourne une loss float.

    Args:
        train_val_setup (tuple): Fixture retournant (modèle, dataloader).
        device (torch.device): Device pour l'évaluation.
    """
    model, dataloader = train_val_setup
    loss = train_yaw_speed.validate_img(model, dataloader, device)
    assert isinstance(loss, float)
