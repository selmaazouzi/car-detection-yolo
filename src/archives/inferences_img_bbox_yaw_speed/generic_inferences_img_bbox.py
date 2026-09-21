import os
import math
import cv2
import torch
import numpy as np
import torchvision.transforms as T
from src.archives.inferences_img_bbox_yaw_speed.models_yaw_img_bbox import (
    YawSpeedRegressor_ResNet18,
    YawSpeedRegressor_MobileNetV3Small,
    YawSpeedRegressor_ConvNeXtSmall,
    YawSpeedRegressor_ConvNeXtTiny,
    YawSpeedRegressor_EfficientNetB0,
    YawSpeedRegressor_EfficientNetB1,
    YawSpeedRegressor_MobileNetV2
)
from mmengine.logging.history_buffer import HistoryBuffer
torch.serialization.add_safe_globals([HistoryBuffer])
from src.inferences.utils import load_detector
import ast
from dotenv import load_dotenv

# --- Chargement des variables d'environnement ---
load_dotenv()
K = np.array(ast.literal_eval(os.getenv("K")))

# Mapping des noms de dossier vers classes
MODEL_CLASSES = {
    "convnext_tiny": YawSpeedRegressor_ConvNeXtTiny,
    "efficientnet_b0": YawSpeedRegressor_EfficientNetB0,
    "mobilenet_v2": YawSpeedRegressor_MobileNetV2,
    "resnet18": YawSpeedRegressor_ResNet18,
    "mobilenet_v3_small": YawSpeedRegressor_MobileNetV3Small,
    "convnext_small": YawSpeedRegressor_ConvNeXtSmall,
    "efficientnet_b1": YawSpeedRegressor_EfficientNetB1,
}

# --- PARAMÈTRES GÉNÉRAUX ---
REAL_VEHICLE_HEIGHT = 0.965  # mètres
REAL_VEHICLE_WIDTH = 1.920   # mètres
FOCAL_LENGTH = K[0][0]
CONF_THRESHOLD = 0.75
DETECTOR_MODE = "yolo"  # "yolo" ou "rtmdet"

# Pour les modèles YOLO
MODEL_PATH = "models/all-rosbag-finetuned/100/v8/small.pt"
CONFIG_PATH = None

# Pour les modèles RTMDet
#MODEL_PATH = "runs/finetuned/mmdet_runs/rtmdet_s/epoch_100.pth" 
#CONFIG_PATH = "runs/finetuned/mmdet_runs/rtmdet_s/modified_config.py" 

# Modèle de régression yaw/vitesse (chemin vers dossier contenant best.pth)
SECOND_MODEL_DIR = "models/yaw_speed_bis/convnext_tiny"
SECOND_MODEL_WEIGHTS = os.path.join(SECOND_MODEL_DIR, "best_model.pth")


# ---------------- Fonctions ----------------
def load_yaw_speed_model(model_dir: str, device: str):
    """
    Charge dynamiquement le modèle de régression yaw/vitesse à partir d'un dossier contenant best_model.pth.

    Args:
        model_dir (str): Chemin vers le dossier contenant best_model.pth.
        device (str): Dispositif de calcul ("cuda" ou "cpu").

    Description:
        - Identifie la classe du modèle à partir du nom du dossier via MODEL_CLASSES.
        - Charge les poids best_model.pth dans le modèle.
        - Met le modèle en mode évaluation.

    Returns:
        torch.nn.Module: Modèle chargé et prêt pour l'inférence.

    Remarques:
        - Lève une erreur si le nom du dossier n'est pas dans MODEL_CLASSES ou si le fichier best_model.pth est absent.
    """
    model_name = os.path.basename(model_dir).lower()
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Le nom du dossier '{model_name}' n'est pas dans MODEL_CLASSES.")

    model_class = MODEL_CLASSES[model_name]
    model = model_class()

    weights_path = os.path.join(model_dir, "best_model.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Fichier de poids non trouvé : {weights_path}")

    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def preprocess_image(crop: np.ndarray):
    """
    Transforme un crop d'image pour le préparer à l'inférence par le modèle de régression.

    Args:
        crop (np.ndarray): Crop de l'image correspondant à une voiture détectée.

    Description:
        - Convertit l'image en PIL.
        - Redimensionne à 224x224 pixels.
        - Convertit en tensor PyTorch.
        - Normalise avec les valeurs standard ImageNet.

    Returns:
        torch.Tensor: Image transformée et prête pour l'inférence.
    """
    preprocess = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
    return preprocess(crop).unsqueeze(0)


def estimate_distance(box: np.ndarray, frame_shape: tuple):
    """
    Estime la distance d'un véhicule à partir de la hauteur et largeur de sa bbox.

    Args:
        box (np.ndarray): Coordonnées de la bbox [x1, y1, x2, y2].
        frame_shape (tuple): Dimensions du frame (H, W, C).

    Description:
        - Calcule D_h et D_w en utilisant la formule pinhole camera.
        - Retourne la moyenne des deux distances comme estimation finale.

    Returns:
        float: Distance estimée en mètres.
    """
    x1, y1, x2, y2 = box.astype(int)
    box_h = y2 - y1
    box_w = x2 - x1
    D_h = (REAL_VEHICLE_HEIGHT * FOCAL_LENGTH) / box_h if box_h > 0 else float('inf')
    D_w = (REAL_VEHICLE_WIDTH * FOCAL_LENGTH) / box_w if box_w > 0 else float('inf')
    return (D_h + D_w) / 2


def draw_annotations(frame: np.ndarray, box: np.ndarray, yaw: float, speed: float, distance: float):
    """
    Dessine sur l'image la bbox, la flèche représentant le yaw et le texte d'information.

    Args:
        frame (np.ndarray): Image sur laquelle dessiner.
        box (np.ndarray): Coordonnées de la bbox [x1, y1, x2, y2].
        yaw (float): Yaw du véhicule en degrés.
        speed (float): Vitesse estimée du véhicule.
        distance (float): Distance estimée du véhicule.

    Description:
        - Dessine un rectangle autour de la voiture.
        - Trace une flèche indiquant la direction (yaw).
        - Affiche le yaw, la vitesse et la distance au-dessus de la bbox.

    Returns:
        np.ndarray: Image annotée.
    """
    x1, y1, x2, y2 = box.astype(int)
    color = (0, 255, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    length = 50
    yaw_rad = math.radians(yaw)
    yaw_deg = yaw_rad * 180/math.pi
    tip_x = int(cx + length * math.cos(yaw_rad))
    tip_y = int(cy + length * math.sin(yaw_rad))
    cv2.arrowedLine(frame, (cx, cy), (tip_x, tip_y), color, 2, tipLength=0.3)

    text_y = max(y1 - 10, 15)
    cv2.putText(frame,
                f"Yaw:{yaw_deg:.2f} Speed:{speed:.1f} Dist:{distance:.1f}",
                (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


def process_images(input_dir: str, output_dir: str, detector, second_model, device: str):
    """
    Traite un ensemble d'images en détectant les véhicules et en estimant yaw, vitesse et distance.

    Args:
        input_dir (str): Répertoire contenant les images à traiter.
        output_dir (str): Répertoire de sortie pour les images annotées.
        detector: Objet détecteur (YOLO ou RTMDet).
        second_model: Modèle de régression yaw/vitesse.
        device (str): Dispositif de calcul ("cuda" ou "cpu").

    Description:
        - Parcourt toutes les images du dossier.
        - Applique le détecteur pour extraire les bbox de voitures.
        - Pour chaque bbox, crop l'image et passe au second modèle.
        - Estime yaw, vitesse et distance.
        - Dessine les annotations sur l'image.
        - Sauvegarde chaque image annotée dans output_dir.
        - Affiche la progression du traitement.

    Remarques:
        - Seules les classes détectées correspondant aux voitures (classe 0) sont utilisées.
        - Les crops vides sont ignorés.
    """
    os.makedirs(output_dir, exist_ok=True)
    img_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])

    for frame_idx, img_file in enumerate(img_files, start=1):
        img_path = os.path.join(input_dir, img_file)
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"Warning: could not read {img_path}, skipping.")
            continue
        orig_frame = frame.copy()

        boxes, scores, classes = detector.detect(frame)
        mask = (scores > CONF_THRESHOLD) & (classes == 0)
        boxes = boxes[mask]

        output_frame = orig_frame.copy()

        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            crop = orig_frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            h, w, _ = frame.shape
            bbox_norm = torch.from_numpy(np.array([x1/w, y1/h, x2/w, y2/h], dtype=np.float32)).unsqueeze(0).to(device)
            input_tensor = preprocess_image(crop).to(device)

            with torch.no_grad():
                pred = second_model(input_tensor, bbox_norm).cpu().numpy().flatten()
            sin_yaw, cos_yaw, vx, vy = pred
            yaw = math.degrees(math.atan2(sin_yaw, cos_yaw))
            speed = math.sqrt(vx**2 + vy**2)

            distance = estimate_distance(box, frame.shape)
            output_frame = draw_annotations(output_frame, box, yaw, speed, distance)

        output_path = os.path.join(output_dir, f"frame_{frame_idx:05d}.jpg")
        cv2.imwrite(output_path, output_frame)
        print(f"Processed {frame_idx}/{len(img_files)}: {img_file}")


# ---------------- Main ----------------
def main():
    """
    Fonction principale pour exécuter la pipeline complète de détection et estimation.

    Description:
        - Initialise le dispositif de calcul (GPU ou CPU).
        - Charge le détecteur choisi (YOLO ou RTMDet).
        - Charge le modèle de régression yaw/vitesse correspondant.
        - Traite toutes les images du répertoire input et les sauvegarde annotées.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    detector = load_detector(
        mode=DETECTOR_MODE,
        model_path=MODEL_PATH,
        device=device,
        config=CONFIG_PATH
    )

    second_model = load_yaw_speed_model(SECOND_MODEL_DIR, device)

    input_dir = "datasets/dataset_gt/images/test"
    output_dir = "src/inferences/output/"
    process_images(input_dir, output_dir, detector, second_model, device)


if __name__ == "__main__":
    main()
