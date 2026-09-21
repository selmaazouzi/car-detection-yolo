import os
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import math
from tqdm import tqdm
from torchvision.models import resnet18
from torchvision.models import mobilenet_v2
from torchvision.models import efficientnet_b0
from torchvision.models import convnext_tiny

from torchvision.models import convnext_small
from torchvision.models import mobilenet_v3_small
from torchvision.models import efficientnet_b1
from ultralytics import YOLO  # ultralytics YOLOv8+ API
import torchvision.transforms.functional as TF
import wandb
import time
from pathlib import Path
os.environ["WANDB_DIR"] = str(Path("src/tools/").resolve())
# ----------------------------
# 1. Modèles CNN
# ----------------------------
import torch
import torch.nn as nn
from torchvision.models import (
    resnet18, mobilenet_v2, efficientnet_b0, convnext_tiny, convnext_small,
    mobilenet_v3_small, efficientnet_b1
)
from src.archives.inferences_img_bbox_yaw_speed.models_yaw_img_bbox import (
    YawSpeedRegressor_ConvNeXtSmall,
    YawSpeedRegressor_ConvNeXtTiny,
    YawSpeedRegressor_EfficientNetB0,
    YawSpeedRegressor_EfficientNetB1,
    YawSpeedRegressor_MobileNetV2,
    YawSpeedRegressor_MobileNetV3Small,
    YawSpeedRegressor_ResNet18
)

# ----------------------------
# 2. Dataset PyTorch
# ----------------------------
class YawSpeedDataset(Dataset):
    """
    Dataset PyTorch pour charger des images entières, leurs annotations yaw, vitesse et bbox.

    Chaque échantillon est une image entière transformée,
    avec la bbox normalisée et une cible [sin(yaw), cos(yaw), vx, vy].

    Args:
        root_dir (str): Répertoire racine contenant les images
        json_path (str): Chemin vers le fichier JSON d'annotations
        split (str): 'train', 'val' ou 'test'
        transform (callable, optional): Transformations à appliquer aux images

    Méthodes :
    __len__() : renvoie la taille du dataset
    __getitem__(idx) : récupère un échantillon (image transformée, bbox, cible) à l'indice idx
    """
    def __init__(self, root_dir, json_path, split, transform=None):
        with open(json_path, 'r') as f:
            self.data = json.load(f)

        self.root_dir = root_dir
        self.split = split

        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((128, 128)),  # taille fixe pour le modèle
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]

        # Chargement image entière
        image_path = os.path.join(self.root_dir, "images", self.split, entry["image"])
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image introuvable : {image_path}")

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        # Appliquer transformation à l'image entière
        image = self.transform(image)

        # Récupérer bbox et normaliser [x, y, w, h] par rapport à la taille d'origine de l'image
        x, y, w, h = entry["bbox"]
        bbox_norm = torch.tensor([x / width, y / height, w / width, h / height], dtype=torch.float32)

        # Encoder yaw en sin et cos
        yaw = entry['yaw']
        yaw_sin = math.sin(yaw)
        yaw_cos = math.cos(yaw)

        target = torch.tensor([yaw_sin, yaw_cos, entry['vx'], entry['vy']], dtype=torch.float32)

        return image, bbox_norm, target


# ----------------------------
# 3. Custom Loss
# ----------------------------

def custom_loss(pred, target, alpha=1.0, beta=1.0, return_details=False):
    """
    Fonction de perte personnalisée combinant la perte MSE sur yaw et vitesse.

    Args:
        pred (torch.Tensor): Prédictions, shape [B, 4]
        target (torch.Tensor): Ground truth, shape [B, 4]
        alpha (float): poids pour la perte yaw
        beta (float): poids pour la perte vitesse
        return_details (bool): si True, renvoie la perte totale + perte yaw + perte vitesse

    Returns:
        torch.Tensor ou tuple: perte totale, ou (perte totale, perte yaw, perte vitesse)
    """
    yaw_loss = torch.nn.functional.mse_loss(pred[:, 0:2], target[:, 0:2])
    speed_loss = torch.nn.functional.mse_loss(pred[:, 2:], target[:, 2:])
    total = alpha * yaw_loss + beta * speed_loss
    if return_details:
        return total, yaw_loss.item(), speed_loss.item()
    return total


# ----------------------------
# 4. Training + Validation
# ----------------------------
def train_one_epoch(model, dataloader, optimizer, device, epoch=None):
    """
    Entraîne le modèle sur une époque complète.

    Args:
        model (nn.Module): modèle à entraîner
        dataloader (DataLoader): DataLoader pour le jeu d'entraînement
        optimizer (torch.optim.Optimizer): optimiseur
        device (torch.device): CPU ou GPU
        epoch (int, optional): numéro de l'époque pour le logging

    Returns:
        float: perte moyenne sur l'époque
    """
    model.train()
    total_loss, total_yaw, total_speed = 0, 0, 0
    progress_bar = tqdm(dataloader, desc="Training", leave=False)
    for img, bbox, target in progress_bar:
        img, bbox, target = img.to(device), bbox.to(device), target.to(device)
        optimizer.zero_grad()
        preds = model(img, bbox)
        loss, yaw_loss, speed_loss = custom_loss(preds, target, return_details=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_yaw += yaw_loss
        total_speed += speed_loss
        progress_bar.set_postfix(loss=loss.item())

    n = len(dataloader)
    avg_loss, avg_yaw, avg_speed = total_loss / n, total_yaw / n, total_speed / n

    if wandb.run:
        wandb.log({
            "train/total_loss": avg_loss,
            "train/yaw_loss": avg_yaw,
            "train/speed_loss": avg_speed,
            "epoch": epoch
        })

    return avg_loss


def validate(model, dataloader, device, epoch=None):
    """
    Évalue le modèle sur un jeu de validation.

    Args:
        model (nn.Module): modèle à évaluer
        dataloader (DataLoader): DataLoader pour le jeu de validation
        device (torch.device): CPU ou GPU
        epoch (int, optional): numéro de l'époque pour le logging

    Returns:
        float: perte moyenne sur la validation
    """
    model.eval()
    total_loss, total_yaw, total_speed = 0, 0, 0
    progress_bar = tqdm(dataloader, desc="Validation", leave=False)
    with torch.no_grad():
        for img, bbox, target in progress_bar:
            img, bbox, target = img.to(device), bbox.to(device), target.to(device)
            preds = model(img, bbox)
            loss, yaw_loss, speed_loss = custom_loss(preds, target, return_details=True)
            total_loss += loss.item()
            total_yaw += yaw_loss
            total_speed += speed_loss
            progress_bar.set_postfix(loss=loss.item())

    n = len(dataloader)
    avg_loss, avg_yaw, avg_speed = total_loss / n, total_yaw / n, total_speed / n

    if wandb.run:
        wandb.log({
            "val/total_loss": avg_loss,
            "val/yaw_loss": avg_yaw,
            "val/speed_loss": avg_speed,
            "epoch": epoch
        })

    return avg_loss



def get_model_class(name):
    """
    Retourne la classe du modèle correspondant au nom donné.

    Args:
        name (str): nom du modèle, ex: 'resnet18', 'mobilenet_v2', etc.

    Returns:
        nn.Module: classe du modèle

    Raises:
        ValueError: si le nom du modèle est inconnu
    """
    if name == "resnet18":
        return YawSpeedRegressor_ResNet18
    elif name == "mobilenet_v2":
        return YawSpeedRegressor_MobileNetV2
    elif name == "efficientnet_b0":
        return YawSpeedRegressor_EfficientNetB0
    elif name == "convnext_tiny":
        return YawSpeedRegressor_ConvNeXtTiny
    elif name == "convnext_small":
        return YawSpeedRegressor_ConvNeXtSmall
    elif name == "mobilenet_v3_small":
        return YawSpeedRegressor_MobileNetV3Small
    elif name == "efficientnet_b1":
        return YawSpeedRegressor_EfficientNetB1 
    else:
        raise ValueError(f"Modèle inconnu : {name}")



def inferences(root_dir, test_json, model_name, device, batch_size=16, max_samples=200):
    """
    Inférences avec modèle perso + récupération bbox via modèle YOLO pré-entraîné .pt

    Args identiques + : 
    - On suppose que le modèle YOLO est dans ./models/yolo/{model_name}.pt
    """
    import time, math, os
    from torch.utils.data import DataLoader

    # Dossiers & chemins
    output_dir = f"./runs_yaw_speed_bis/{model_name}"
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, 'best_model.pth')

    yolo_model_path = f"./models/all-rosbag-finetuned/100/v8/nano.pt"
    if not os.path.exists(yolo_model_path):
        raise FileNotFoundError(f"Modèle YOLO non trouvé : {yolo_model_path}")

    # Charger dataset + loader
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])
    test_dataset = YawSpeedDataset(root_dir, test_json, "test", transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Charger modèle perso
    model_class = get_model_class(model_name)
    model = model_class().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Charger modèle YOLO (Ultralytics)
    yolo_model = YOLO(yolo_model_path)

    results_file = os.path.join(output_dir, "pred_vs_gt.txt")
    with open(results_file, "w") as f:
        f.write("Sample\tGT_Yaw\tPred_Yaw\tGT_vx\tGT_vy\tPred_vx\tPred_vy\tGT_Speed_kmh\tPred_Speed_kmh\tYOLO_BBox\n")

    print("\n Prédictions vs Ground Truth et bbox YOLO:\n")

    total_time = 0.0
    total_samples = 0

    with torch.no_grad():
        for i, (img, bbox, target) in enumerate(test_loader):  # dataset renvoie img, bbox, target
            # img: batch tensor (B, C, H, W)
            # bbox: batch tensor, target: batch tensor

            batch_size_actual = img.size(0)
            img = img.to(device)
            target = target.to(device)

            # Pour prédire la bbox via YOLO, il faut l'image en numpy PIL (pas redimensionnée 128x128)
            # Or ici on a un transform (Resize 128x128) -> On doit récupérer l'image originale sans transform.
            # Donc, idéalement, il faut que YawSpeedDataset fournisse aussi l'image originale non transformée.
            # Si pas possible, on fait avec l'image redimensionnée (moins idéal mais possible pour test).

            # Convertir batch tensor (C,H,W) en PIL pour YOLO (un par un)
            imgs_for_yolo = []
            for b in range(batch_size_actual):
                pil_img = TF.to_pil_image(img[b].cpu())  # C,H,W -> PIL Image
                imgs_for_yolo.append(pil_img)

            # Stocker résultats pour batch
            batch_preds = []

            for j, pil_img in enumerate(imgs_for_yolo):
                # Inférence bbox YOLO sur l'image PIL
                yolo_results = yolo_model(pil_img)

                # yolo_results est une liste de résultats (1 image)
                # On prend la bbox la plus confiante (si plusieurs)
                boxes = yolo_results[0].boxes.xyxy.cpu().numpy()  # shape (N,4)
                scores = yolo_results[0].boxes.conf.cpu().numpy() if hasattr(yolo_results[0].boxes, 'conf') else None

                if len(boxes) == 0:
                    # Pas de bbox détectée -> bbox par défaut full image (normalized)
                    bbox_yolo = torch.tensor([0, 0, 1, 1], dtype=torch.float32, device=device).unsqueeze(0)
                else:
                    # Prendre bbox la plus confiante
                    if scores is not None:
                        best_idx = scores.argmax()
                        best_box = boxes[best_idx]
                    else:
                        best_box = boxes[0]

                    # Normaliser bbox dans [0,1] relatif à taille image
                    w_img, h_img = pil_img.size
                    x_min, y_min, x_max, y_max = best_box
                    x_min /= w_img
                    x_max /= w_img
                    y_min /= h_img
                    y_max /= h_img

                    bbox_yolo = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32, device=device).unsqueeze(0)

                # bbox_yolo shape (1,4)
                # Model perso attend bbox shape (B,4) donc on reshape à batch=1
                # On peut passer bbox_yolo et l'image à la taille attendue (128x128)

                # Préparer image transformée pour modèle perso (déjà fait en img[b])
                input_img = img[j].unsqueeze(0)  # (1, C, H, W)

                # Passer au modèle perso
                pred = model(input_img, bbox_yolo).squeeze(0)  # (4,)

                # Récupérer target j
                tgt = target[j]

                # Calculs yaw, vitesse
                pred_yaw = math.degrees(math.atan2(pred[0].item(), pred[1].item()))
                gt_yaw = math.degrees(math.atan2(tgt[0].item(), tgt[1].item()))

                pred_vx, pred_vy = pred[2].item(), pred[3].item()
                pred_speed = math.sqrt(pred_vx**2 + pred_vy**2) * 3.6

                gt_vx, gt_vy = tgt[2].item(), tgt[3].item()
                gt_speed = math.sqrt(gt_vx**2 + gt_vy**2) * 3.6

                # Affichage console
                print(f"Sample {i*batch_size + j + 1}:")
                print(f"  GT    -> Yaw: {gt_yaw:.2f}°, vx: {gt_vx:.2f}, vy: {gt_vy:.2f}")
                print(f"  Pred  -> Yaw: {pred_yaw:.2f}°, vx: {pred_vx:.2f}, vy: {pred_vy:.2f}")
                print(f"  Speed GT : {gt_speed:.2f} km/h | Speed Pred : {pred_speed:.2f} km/h")
                print(f"  YOLO BBox (norm) : {bbox_yolo.cpu().numpy().flatten()}")
                print("-" * 50)

                # Sauvegarde résultats
                with open(results_file, "a") as f:
                    f.write(f"{i*batch_size + j + 1}\t"
                            f"{gt_yaw:.2f}\t{pred_yaw:.2f}\t"
                            f"{gt_vx:.2f}\t{gt_vy:.2f}\t"
                            f"{pred_vx:.2f}\t{pred_vy:.2f}\t"
                            f"{gt_speed:.2f}\t{pred_speed:.2f}\t"
                            f"{','.join(map(str, bbox_yolo.cpu().numpy().flatten()))}\n")

                total_samples += 1

                if total_samples >= max_samples:
                    avg_inference_time = total_time / total_samples if total_samples > 0 else 0
                    wandb.log({"test/avg_inference_time_s": avg_inference_time})
                    print(f"\n⏱ Temps d'inférence moyen : {avg_inference_time:.6f} s / image")
                    return

# ----------------------------
# 5. Main
# ----------------------------
def main():
    """
    Fonction principale pour entraîner et valider un modèle sur un dataset.

    - Configure device, batch size, epochs, patience
    - Charge les datasets train/val
    - Instancie le modèle choisi
    - Entraîne avec early stopping
    - Sauvegarde le meilleur modèle
    - Effectue des inférences sur le jeu test
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    batch_size = 16
    epochs = 100
    patience = 10

    # Chemins
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root1 = os.path.dirname(script_dir)
    root2 = os.path.dirname(root1)
    root_dir = os.path.join(root2, "datasets", "dataset_gt")
    cnn_dir = os.path.join(root2, "datasets", "processed_cnn_dataset")
    train_json = os.path.join(cnn_dir, "train.json")
    val_json = os.path.join(cnn_dir, "val.json")
    test_json = os.path.join(cnn_dir, "test.json")

    # Transformations
    transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])

    # Dataset : on suppose que YawSpeedDataset renvoie (img, bbox, target)
    train_dataset = YawSpeedDataset(root_dir, train_json, "train", transform)
    val_dataset = YawSpeedDataset(root_dir, val_json, "val", transform)
    test_dataset = YawSpeedDataset(root_dir, test_json, "test", transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model_names = ["convnext_small", "mobilenet_v3_small", "efficientnet_b1"]

    for model_name in model_names:
        wandb.init(
            project="speed_yaw_detection_bis",
            name=f"{model_name}",
            config={
                "model": model_name,
                "batch_size": batch_size,
                "epochs": epochs,
                "learning_rate": 0.001
            },
            reinit=True
        )
        print(f"\n🏁 Entraînement du modèle : {model_name}")
        output_dir = f"./runs_yaw_speed_bis/{model_name}"
        os.makedirs(output_dir, exist_ok=True)

        model_class = get_model_class(model_name)
        model = model_class().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        best_val_loss = float('inf')
        epochs_no_improve = 0
        train_losses, val_losses = [], []

        for epoch in range(epochs):
            start_time = time.time()
            print(f"\n📌 Epoch {epoch+1}/{epochs} - {model_name}")

            train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
            val_loss = validate(model, val_loader, device, epoch)
            elapsed = time.time() - start_time

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(f"✅ Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | ⏱ {elapsed:.2f}s")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), os.path.join(output_dir, 'best_model.pth'))
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"⏹️ Early stopping après {epoch+1} epochs.")
                    break

        # Courbe de loss
        plt.figure()
        plt.plot(range(1, len(train_losses)+1), train_losses, label="Train Loss")
        plt.plot(range(1, len(val_losses)+1), val_losses, label="Val Loss")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title(f'{model_name} - Loss Curve')
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'loss_curve.png'))
        plt.close()

        # Inférence test
        model.load_state_dict(torch.load(os.path.join(output_dir, 'best_model.pth')))
        test_loss = validate(model, test_loader, device)
        print(f"🧪 {model_name} - Test Loss: {test_loss:.4f}")

        # Si ta fonction inferences attend un dataset classique,
        # assure-toi qu'elle sait gérer (img, bbox, target)
        inferences(root_dir, test_json, model_name, device)

        wandb.finish()



if __name__ == "__main__":
    main()