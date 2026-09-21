# ----------------------------
# 0. Imports
# ----------------------------
import os, json, time, math
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import torchvision.transforms.functional as TF
import wandb
from pathlib import Path
os.environ["WANDB_DIR"] = str(Path("src/tools/").resolve())

# ----------------------------
# 1. Modèles CNN
# # ----------------------------


from src.rtmaps_detection.models_yaw_speed_distance import (
    YawSpeedDistRegressor_ResNet18,
    YawSpeedDistRegressor_ConvNeXtTiny,
    YawSpeedDistRegressor_ConvNeXtSmall,
    YawSpeedDistRegressor_MobileNetV2,
    YawSpeedDistRegressor_EfficientNetB0,
    YawSpeedDistRegressor_MobileNetV3Small,
    YawSpeedDistRegressor_EfficientNetB1,
)


# ----------------------------
# 2. Dataset PyTorch corrigé
# ----------------------------
class YawSpeedDistDataset(Dataset):
    """Dataset pour [sin(yaw), cos(yaw), vx, vy, distance]"""
    def __init__(self, json_path, root_dir, split, transform=None, pad=0.1):
        """
        Args:
            json_path (str): chemin vers le json préparé (train/val/test)
            root_dir (str): dossier racine contenant images/split
            split (str): 'train'/'val'/'test'
            transform (callable, optional): transform PyTorch
            pad (float): padding autour de la bbox normalisée
        """
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.root_dir = root_dir
        self.split = split
        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((128,128)),
            transforms.ToTensor()
        ])
        self.pad = pad

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        img_path = os.path.join(self.root_dir, "images", self.split, entry["image"])
        image = Image.open(img_path).convert("RGB")
        width, height = image.size

        # --- Crop bbox avec padding ---
        x1, y1, w, h = entry["bbox"]
        x1 = max(0, x1 - self.pad)
        y1 = max(0, y1 - self.pad)
        x2 = min(1.0, x1 + w + 2*self.pad)
        y2 = min(1.0, y1 + h + 2*self.pad)

        # Convertir en pixels
        x1_px, y1_px = int(x1*width), int(y1*height)
        x2_px, y2_px = int(x2*width), int(y2*height)
        crop = image.crop((x1_px, y1_px, x2_px, y2_px))

        if self.transform:
            crop = self.transform(crop)

        # bbox normalisée relative au crop
        bbox_norm = torch.tensor([0.0, 0.0, (x2-x1)/(x2-x1), (y2-y1)/(y2-y1)], dtype=torch.float32)
        # Ici tu peux juste passer [0,0,1,1] puisque le crop couvre tout le bbox

        # Target
        yaw = entry['yaw']
        yaw_sin = math.sin(yaw)
        yaw_cos = math.cos(yaw)
        target = torch.tensor([yaw_sin, yaw_cos, entry['vx'], entry['vy'], entry['distance']], dtype=torch.float32)

        return crop, bbox_norm, target


# ----------------------------
# 2. Custom Loss
# ----------------------------
def custom_loss(pred, target, alpha=1.0, beta=1.0, gamma=1.0, return_details=False):
    """
    Perte MSE pondérée pour yaw, vitesse et distance.
    Les poids sont calculés pour donner plus d'importance aux valeurs "hors norme".
    
    Args:
        pred (tensor): (batch, 5) [cos(yaw), sin(yaw), vx, vy, distance]
        target (tensor): (batch, 5) labels correspondants
        alpha, beta, gamma (float): poids pour yaw, vitesse et distance
        return_details (bool): si True, retourne aussi chaque composante
    """

    # ----------------- Yaw -----------------
    # Angle vrai en radians
    yaw_angle = torch.atan2(target[:,1], target[:,0])
    # Poids : plus l'angle est grand, plus la perte est importante
    w_yaw = (torch.abs(yaw_angle) / torch.pi) ** 0.5 + 0.1
    yaw_mse = ((pred[:,0:2] - target[:,0:2])**2).sum(dim=1)
    yaw_loss = (yaw_mse * w_yaw).mean()

    # ----------------- Speed -----------------
    speed_mag = target[:,2:4].norm(dim=1)
    speed_mean = speed_mag.mean()
    # Pondération pour forcer le réseau à apprendre la dynamique
    w_speed = ((speed_mag - speed_mean).abs() / (speed_mean + 1e-3)) ** 0.5 + 0.1
    speed_mse = ((pred[:,2:4] - target[:,2:4])**2).sum(dim=1)
    speed_loss = (speed_mse * w_speed).mean()

    # ----------------- Distance -----------------
    dist_mean = target[:,4].mean()
    w_dist = ((target[:,4] - dist_mean).abs() / (dist_mean + 1e-3)) ** 0.5 + 0.1
    dist_mse = (pred[:,4] - target[:,4])**2
    dist_loss = (dist_mse * w_dist).mean()

    # ----------------- Total -----------------
    total = alpha * yaw_loss + beta * speed_loss + gamma * dist_loss

    if return_details:
        return total, yaw_loss.item(), speed_loss.item(), dist_loss.item()
    return total

# ----------------------------
# 3. Training / Validation
# ----------------------------
def train_one_epoch(model, dataloader, optimizer, device, epoch=None):
    model.train()
    total_loss = total_yaw = total_speed = total_dist = 0
    for img, bbox, target in tqdm(dataloader, desc="Train", leave=False):
        img, bbox, target = img.to(device), bbox.to(device), target.to(device)
        optimizer.zero_grad()
        pred = model(img, bbox)
        loss, yaw_l, speed_l, dist_l = custom_loss(pred, target, return_details=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_yaw += yaw_l
        total_speed += speed_l
        total_dist += dist_l
    n = len(dataloader)
    avg_loss = total_loss/n
    if wandb.run:
        wandb.log({
            "train/total_loss": avg_loss,
            "train/yaw_loss": total_yaw/n,
            "train/speed_loss": total_speed/n,
            "train/dist_loss": total_dist/n,
            "epoch": epoch
        })
    return avg_loss

def validate(model, dataloader, device, epoch=None):
    model.eval()
    total_loss = total_yaw = total_speed = total_dist = 0
    with torch.no_grad():
        for img, bbox, target in tqdm(dataloader, desc="Val", leave=False):
            img, bbox, target = img.to(device), bbox.to(device), target.to(device)
            pred = model(img, bbox)
            loss, yaw_l, speed_l, dist_l = custom_loss(pred, target, return_details=True)
            total_loss += loss.item()
            total_yaw += yaw_l
            total_speed += speed_l
            total_dist += dist_l
    n = len(dataloader)
    avg_loss = total_loss/n
    if wandb.run:
        wandb.log({
            "val/total_loss": avg_loss,
            "val/yaw_loss": total_yaw/n,
            "val/speed_loss": total_speed/n,
            "val/dist_loss": total_dist/n,
            "epoch": epoch
        })
    return avg_loss

# ----------------------------
# 3. Main Training Script
# ----------------------------
def get_model_class(name):
    """
    Retourne la classe du modèle correspondant au nom donné.

    Args:
        name (str): nom du modèle, ex: 'resnet18', 'mobilenet_v2', etc.

    Returns:
        nn.Module: classe du modèle
    """
    if name == "resnet18":
        return YawSpeedDistRegressor_ResNet18
    elif name == "mobilenet_v2":
        return YawSpeedDistRegressor_MobileNetV2
    elif name == "efficientnet_b0":
        return YawSpeedDistRegressor_EfficientNetB0
    elif name == "convnext_tiny":
        return YawSpeedDistRegressor_ConvNeXtTiny
    elif name == "convnext_small":
        return YawSpeedDistRegressor_ConvNeXtSmall
    elif name == "mobilenet_v3_small":
        return YawSpeedDistRegressor_MobileNetV3Small
    elif name == "efficientnet_b1":
        return YawSpeedDistRegressor_EfficientNetB1
    else:
        raise ValueError(f"Modèle inconnu : {name}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 16
    epochs = 150
    patience = 20

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.join(script_dir, "datasets", "dataset_gt")
    cnn_dir = os.path.join(script_dir, "datasets", "processed_cnn_dataset")
    train_json = os.path.join(cnn_dir, "train.json")
    val_json = os.path.join(cnn_dir, "val.json")
    test_json = os.path.join(cnn_dir, "test.json")

    transform = transforms.Compose([transforms.Resize((128,128)), transforms.ToTensor()])

    train_dataset = YawSpeedDistDataset(train_json,root_dir,"train", transform)
    val_dataset = YawSpeedDistDataset(val_json, root_dir, "val", transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model_names = ["resnet18","convnext_tiny","convnext_small"]

    for model_name in model_names:
        print(f"\n Entraînement du modèle : {model_name}")
        output_dir = f"./runs_yaw_speed_dist_corrected_v2/{model_name}"
        os.makedirs(output_dir, exist_ok=True)

        model_class = get_model_class(model_name)
        model = model_class().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        best_val = float('inf')
        epochs_no_improve = 0

        wandb.init(project="yaw_speed_distance", name=model_name, reinit=True,
                   config={"model": model_name, "batch_size": batch_size, "epochs": epochs, "lr": 0.001})

        train_losses, val_losses = [], []

        for epoch in range(epochs):
            print(f"\n📌 Epoch {epoch+1}/{epochs} - {model_name}")
            train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
            val_loss = validate(model, val_loader, device, epoch)

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            print(f"✅ Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            # Early stopping
            if val_loss < best_val:
                best_val = val_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), os.path.join(output_dir,"best_model.pth"))
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print("⏹️ Early stopping!")
                    break

        # Optionnel : sauvegarde courbes loss
        plt.figure()
        plt.plot(range(1, len(train_losses)+1), train_losses, label="Train Loss")
        plt.plot(range(1, len(val_losses)+1), val_losses, label="Val Loss")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{model_name} - Loss Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, 'loss_curve.png'))
        plt.close()

        wandb.finish()


if __name__ == "__main__":
    main()
