import os
import math
import cv2
import torch
import numpy as np
import torchvision.transforms as T
import ast
import json
from dotenv import load_dotenv
from src.rtmaps_detection.models_yaw_speed_distance import (
    YawSpeedDistRegressor_ResNet18,
    YawSpeedDistRegressor_MobileNetV3Small,
    YawSpeedDistRegressor_ConvNeXtSmall,
    YawSpeedDistRegressor_ConvNeXtTiny,
    YawSpeedDistRegressor_EfficientNetB0,
    YawSpeedDistRegressor_EfficientNetB1,
    YawSpeedDistRegressor_MobileNetV2
)
from src.inferences.utils import load_detector

# --- Chargement des variables d'environnement ---
load_dotenv()
K = np.array(ast.literal_eval(os.getenv("K")))

# Mapping des noms de dossier vers classes
MODEL_CLASSES = {
    "convnext_tiny": YawSpeedDistRegressor_ConvNeXtTiny,
    "efficientnet_b0": YawSpeedDistRegressor_EfficientNetB0,
    "mobilenet_v2": YawSpeedDistRegressor_MobileNetV2,
    "resnet18": YawSpeedDistRegressor_ResNet18,
    "mobilenet_v3_small": YawSpeedDistRegressor_MobileNetV3Small,
    "convnext_small": YawSpeedDistRegressor_ConvNeXtSmall,
    "efficientnet_b1": YawSpeedDistRegressor_EfficientNetB1,
}

class GenericInferencer:
    """
    Classe générique pour l'inférence sur des images : détection d'objets et prédiction
    de yaw, vitesse et distance avec comparaison optionnelle aux données GT.

    Attributes
    ----------
    conf_threshold : float
        Seuil de confiance pour filtrer les détections.
    device : str
        Dispositif d'exécution du modèle ('cuda' ou 'cpu').
    second_model : torch.nn.Module
        Modèle de régression yaw/vitesse/distance chargé.

    """
    def __init__(self,
                 detector_mode="yolo",
                 model_path=None,
                 config_path=None,
                 second_model_dir=None,
                 conf_threshold=0.75,
                 device=None):
        self.conf_threshold = conf_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Charger détecteur
        self.detector = load_detector(
            mode=detector_mode,
            model_path=model_path,
            device=self.device,
            config=config_path
        )
        """
        Initialise le GenericInferencer, charge le détecteur et le modèle de régression.

        Parameters
        ----------
        detector_mode : str, optional
            Mode du détecteur ('yolo' ou 'rtmdet'), par défaut "yolo".
        model_path : str
            Chemin vers le modèle de détection.
        config_path : str or None
            Chemin vers le fichier de configuration du détecteur.
        second_model_dir : str
            Répertoire contenant le second modèle (yaw/speed/distance).
        conf_threshold : float, optional
            Seuil de confiance pour filtrer les détections, par défaut 0.75.
        device : str, optional
            Dispositif d'exécution ('cuda' ou 'cpu'). Si None, sélection automatique.
        """
        # Charger second modèle
        if second_model_dir is None:
            raise ValueError("second_model_dir doit être fourni.")
        self.second_model = self.load_yaw_speed_model(second_model_dir)

    def load_yaw_speed_model(self, model_dir: str):
        """
        Charge le modèle de régression yaw/vitesse/distance.

        Parameters
        ----------
        model_dir : str
            Répertoire contenant les poids du modèle (best_model.pth).

        Returns
        -------
        torch.nn.Module
            Modèle chargé et prêt pour l'inférence.

        Raises
        ------
        ValueError
            Si le nom de dossier ne correspond à aucun modèle connu.
        FileNotFoundError
            Si le fichier de poids n'existe pas.
        """
        model_name = os.path.basename(model_dir).lower()
        if model_name not in MODEL_CLASSES:
            raise ValueError(f"Nom de dossier inconnu : {model_name}")

        model_class = MODEL_CLASSES[model_name]
        model = model_class()
        weights_path = os.path.join(model_dir, "best_model.pth")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Fichier de poids non trouvé : {weights_path}")

        model.load_state_dict(torch.load(weights_path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    @staticmethod
    def preprocess_image(crop: np.ndarray):
        """
        Prépare un crop d'image pour le modèle de régression.

        Parameters
        ----------
        crop : np.ndarray
            Image cropée correspondant à l'objet détecté.

        Returns
        -------
        torch.Tensor
            Image transformée et normalisée, dimension [1, C, H, W].
        """
        preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])
        return preprocess(crop).unsqueeze(0)

    @staticmethod
    def draw_annotations(frame: np.ndarray, box: np.ndarray, yaw: float, vx: float, vy: float, distance: float):
        """
        Dessine la bounding box, la flèche de yaw et les informations sur l'image.

        Parameters
        ----------
        frame : np.ndarray
            Image sur laquelle dessiner.
        box : np.ndarray
            Bounding box (x1, y1, x2, y2).
        yaw : float
            Angle yaw prédit en degrés.
        vx : float
            Vitesse selon l'axe x.
        vy : float
            Vitesse selon l'axe y.
        distance : float
            Distance prédite.

        Returns
        -------
        np.ndarray
            Image annotée.
        """
        x1, y1, x2, y2 = box.astype(int)
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        length = 50
        yaw_rad = math.radians(yaw)
        tip_x = int(cx + length * math.cos(yaw_rad))
        tip_y = int(cy + length * math.sin(yaw_rad))
        cv2.arrowedLine(frame, (cx, cy), (tip_x, tip_y), color, 2, tipLength=0.3)

        text_y = max(y1 - 10, 15)
        cv2.putText(frame, f"Yaw:{yaw:.2f} Vx:{vx:.1f} Vy:{vy:.1f} Dist:{distance:.1f}",
                    (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame

    def infer_on_image(self, frame: np.ndarray, gt_json_path: str = None):
        """
        Effectue l'inférence sur une seule image et compare aux GT si disponible.

        Parameters
        ----------
        frame : np.ndarray
            Image d'entrée.
        gt_json_path : str, optional
            Chemin vers le fichier JSON contenant les données GT.

        Returns
        -------
        tuple
            frame_out : np.ndarray
                Image annotée.
            results : list of dict
                Liste des résultats pour chaque objet détecté contenant :
                - 'box': bounding box
                - 'yaw_pred': yaw prédit
                - 'vx_pred': vitesse x prédite
                - 'vy_pred': vitesse y prédite
                - 'distance_pred': distance prédite
                - 'yaw_gt', 'vx_gt', 'vy_gt', 'distance_gt': valeurs GT si disponibles
        """
        orig_frame = frame.copy()
        boxes, scores, classes = self.detector.detect(frame)
        mask = (scores > self.conf_threshold) & (classes == 0)
        boxes = boxes[mask]

        # Charger GT
        gt_yaw, gt_distance = (None, None)
        if gt_json_path and os.path.exists(gt_json_path):
            with open(gt_json_path, "r") as f:
                gt_info = json.load(f)
                oppx, oppy = gt_info.get("oppx", 0), gt_info.get("oppy", 0)
                vx_gt, vy_gt = gt_info.get("vx", 0), gt_info.get("vy", 0)
                gt_yaw = gt_info.get("yaw", 0)
                gt_distance = math.sqrt(oppx**2 + oppy**2)

        results = []
        for box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            crop = orig_frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            h, w, _ = frame.shape
            bbox_norm = torch.tensor([[x1/w, y1/h, x2/w, y2/h]], dtype=torch.float32).to(self.device)
            input_tensor = self.preprocess_image(crop).to(self.device)

            with torch.no_grad():
                pred = self.second_model(input_tensor, bbox_norm).cpu().numpy().flatten()

            sin_yaw, cos_yaw, vx_pred, vy_pred, distance_pred = pred
            yaw_pred = math.atan2(sin_yaw, cos_yaw)

            results.append({
                "box": box,
                "yaw_pred": yaw_pred,
                "vx_pred": vx_pred,
                "vy_pred": vy_pred,
                "distance_pred": distance_pred,
                "yaw_gt": gt_yaw,
                "vx_gt": vx_gt,
                "vy_gt": vy_gt,
                "distance_gt": gt_distance
            })

            frame = self.draw_annotations(frame, box, yaw_pred, vx_pred, vy_pred, distance_pred)

        return frame, results

    def process_images(self, input_dir: str, output_dir: str, gt_dir: str = None):
        """
        Traite toutes les images d'un dossier et enregistre les résultats annotés.

        Parameters
        ----------
        input_dir : str
            Répertoire contenant les images d'entrée.
        output_dir : str
            Répertoire pour sauvegarder les images annotées.
        gt_dir : str, optional
            Répertoire contenant les fichiers JSON GT correspondants.
        """
        os.makedirs(output_dir, exist_ok=True)
        img_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))])

        for idx, img_file in enumerate(img_files, start=1):
            frame_path = os.path.join(input_dir, img_file)
            frame = cv2.imread(frame_path)
            if frame is None:
                print(f"Warning: impossible de lire {frame_path}, skipping.")
                continue

            base_name = os.path.splitext(os.path.basename(img_file))[0]
            gt_json_path = os.path.join(gt_dir, f"{base_name}.json") if gt_dir else None

            frame_out, results = self.infer_on_image(frame, gt_json_path)

            # Print Pred vs GT
            for r in results:
                print(f"{img_file}: Pred -> Yaw:{r['yaw_pred']:.2f}, "
                      f"VX:{r['vx_pred']:.1f}, VY:{r['vy_pred']:.1f}, Dist:{r['distance_pred']:.1f} | "
                      f"GT -> Yaw:{r['yaw_gt']}, VX:{r['vx_gt']}, Vy:{r['vy_gt']}, Dist:{r['distance_gt']}")

            output_path = os.path.join(output_dir, f"frame_{idx:05d}.jpg")
            cv2.imwrite(output_path, frame_out)
            print(f"Processed {idx}/{len(img_files)}: {img_file}")


if __name__ == "__main__":
    inferencer = GenericInferencer(
        detector_mode="rtmdet", # rtmdet ou yolo
        model_path="runs/finetuned/mmdet_runs/rtmdet_s/epoch_100.pth",
        config_path="src/rtmdet_configs/rtmdet_s.py", # None pour YOLO
        second_model_dir="models/yaw_speed_dist/convnext_tiny",
        conf_threshold=0.75
    )

    inferencer.process_images(
        input_dir="datasets/dataset_gt/images/test",
        output_dir="src/inferences/output/",
        gt_dir="donnees/donnees_rosbag/"
    )
