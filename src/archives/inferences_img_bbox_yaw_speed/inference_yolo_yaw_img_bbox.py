import rtmaps.types
from rtmaps.base_component import BaseComponent
import rtmaps.core as rt
import numpy as np
import math
import random
import torch
import torchvision.transforms as T
from ultralytics import YOLO
try:
    # Cas où le projet est vu comme package (Sphinx / Poetry)
    from models_yaw_img_bbox import (
        YawSpeedRegressor_ConvNeXtTiny,
        YawSpeedRegressor_EfficientNetB0,
        YawSpeedRegressor_MobileNetV2,
        YawSpeedRegressor_ResNet18,
        YawSpeedRegressor_MobileNetV3Small,
        YawSpeedRegressor_ConvNeXtSmall,
        YawSpeedRegressor_EfficientNetB1    
    )
except ImportError:
    # Cas RTMaps (exécuté sans notion de package)
    from src.archives.inferences_img_bbox_yaw_speed.models_yaw_img_bbox import  (
        YawSpeedRegressor_ConvNeXtTiny,
        YawSpeedRegressor_EfficientNetB0,
        YawSpeedRegressor_MobileNetV2,
        YawSpeedRegressor_ResNet18,
        YawSpeedRegressor_MobileNetV3Small,
        YawSpeedRegressor_ConvNeXtSmall,
        YawSpeedRegressor_EfficientNetB1
    )

classNames = ["f1car"]
MODEL_CLASSES = {
    "convnext_tiny": YawSpeedRegressor_ConvNeXtTiny,
    "efficientnet_b0": YawSpeedRegressor_EfficientNetB0,
    "mobilenet_v2": YawSpeedRegressor_MobileNetV2,
    "resnet18": YawSpeedRegressor_ResNet18,
    "mobilenet_v3_small": YawSpeedRegressor_MobileNetV3Small,
    "convnext_small": YawSpeedRegressor_ConvNeXtSmall,
    "efficientnet_b1": YawSpeedRegressor_EfficientNetB1,
}

def RGBTo32bitInt(r, g, b):
    """
    Convertit des composantes R, G, B en un entier 32 bits.

    Args:
        r (int): Composante rouge (0-255).
        g (int): Composante verte (0-255).
        b (int): Composante bleue (0-255).

    Returns:
        int: Valeur entière représentant la couleur.
    """
    return int('%02x%02x%02x' % (r, g, b), 16)

class rtmaps_python(BaseComponent):
    """
    Composant RTMaps pour la détection de véhicules et l'estimation de la direction (yaw)
    et de la vitesse à partir d'une image et de la bbox.

    Propriétés dynamiques :
        - model: Chemin vers le modèle YOLO (.pt) pour la détection.
        - yaw_speed_model: Chemin vers le modèle de régression yaw/vitesse (.pth).
        - confidence: Seuil de confiance pour YOLO.
        - useGPU: Booléen pour utiliser le GPU si disponible.
        - focal_length: Longueur focale de la caméra.
        - real_vehicle_height: Hauteur réelle du véhicule (mètres).
        - real_vehicle_width: Largeur réelle du véhicule (mètres).
        - display_boxes: Affichage des boîtes englobantes.
        - display_yaw: Affichage de la flèche indiquant le yaw.
    """

    def __init__(self):
        """Initialise le composant RTMaps."""
        BaseComponent.__init__(self)

    def Dynamic(self):
        """
        Définit dynamiquement les propriétés, entrées et sorties du composant.
        """
        self.add_property("model", "YOLO .pt", rtmaps.types.FILE)
        self.add_property("yaw_speed_model", "YawSpeed .pth", rtmaps.types.FILE)
        self.add_property("confidence", 0.85)
        self.add_property("useGPU", True)
        self.add_property("focal_length", 960)
        self.add_property("real_vehicle_height", 0.965)
        self.add_property("real_vehicle_width", 1.920)
        self.add_property("display_boxes", True)
        self.add_property("display_yaw", True)

        self.add_input("in", rtmaps.types.IPL_IMAGE)
        self.add_output("nb_vehicles", rtmaps.types.AUTO)
        self.add_output("detected_boxes", rtmaps.types.DRAWING_OBJECT, buffer_size=50)

    def Birth(self):
        """
        Initialise le composant à la naissance.

        - Charge le modèle YOLO pour la détection.
        - Charge dynamiquement le modèle de régression yaw/vitesse selon MODEL_CLASSES.
        - Initialise les transformations d'image.
        - Définit les paramètres de la caméra et d'affichage.
        """
        useGPU = self.properties["useGPU"].data
        self.myDevice = 'cpu'
        if useGPU and torch.cuda.is_available():
            torch.cuda.set_device(0)
            self.myDevice = 0
            print("GPU is available and being used")
        else:
            print("Using CPU only")

        # YOLO detection model
        self.weight = self.properties["model"].data
        self.model = YOLO(self.weight)
        self.confidence = self.properties["confidence"].data
        self.colors = [[random.randint(0, 255) for _ in range(3)] for _ in classNames]

        # Yaw/Speed model
        yaw_speed_weights = self.properties["yaw_speed_model"].data
        # Détecter le type de modèle depuis le nom du fichier (ex: "resnet18_best.pth")
        model_name = None
        for key in MODEL_CLASSES.keys():
            if key in yaw_speed_weights.lower():
                model_name = key
                break
        if model_name is None:
            raise ValueError(f"Nom du modèle inconnu dans MODEL_CLASSES pour {yaw_speed_weights}")

        ModelClass = MODEL_CLASSES[model_name]
        self.yawspeed_model = ModelClass()
        self.yawspeed_model.load_state_dict(torch.load(yaw_speed_weights, map_location=self.myDevice))
        self.yawspeed_model.to(self.myDevice)
        self.yawspeed_model.eval()

        # Prétraitement images
        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        self.focal_length = float(self.properties["focal_length"].data)
        self.real_vehicle_height = float(self.properties["real_vehicle_height"].data)
        self.real_vehicle_width = float(self.properties["real_vehicle_width"].data)
        self.display_boxes = bool(self.properties["display_boxes"].data)
        self.display_yaw = bool(self.properties["display_yaw"].data)

    def Core(self):
        """
        Boucle principale du composant RTMaps.

        - Récupère l'image d'entrée.
        - Effectue la détection de véhicules avec YOLO.
        - Pour chaque véhicule détecté :
            - Estime le yaw et la vitesse avec le modèle de régression.
            - Calcule la distance approximative à partir des dimensions de la boîte.
            - Ajoute les informations visuelles dans `detected_boxes`.
        - Envoie le nombre de véhicules détectés et les objets dessinés sur les sorties.
        """
        img = self.inputs["in"].ioelt.data.image_data
        h, w = img.shape[:2]

        results = self.model.predict(
            np.array(img),
            device=self.myDevice,
            stream=False,
            conf=self.confidence
        )[0]

        detected_boxes = rtmaps.types.Ioelt()
        detected_boxes.data = []
        nb_vehicles = 0
        i = 0

        img_tensor = self.preprocess(img).unsqueeze(0).to(self.myDevice)

        for box in results.boxes:
            cls = int(box.cls[0])
            if cls == 0:
                nb_vehicles += 1

            r_c, g_c, b_c = self.colors[cls]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            box_w = x2 - x1
            box_h = y2 - y1
            bbox_norm = torch.tensor([
                (x1 + box_w / 2) / w,
                (y1 + box_h / 2) / h,
                box_w / w,
                box_h / h
            ], dtype=torch.float32).unsqueeze(0).to(self.myDevice)
            
            if self.display_yaw:
                with torch.no_grad():
                    sin_yaw, cos_yaw, vx, vy = self.yawspeed_model(img_tensor, bbox_norm).cpu().numpy().flatten()
                yaw = math.atan2(sin_yaw, cos_yaw)
                speed = math.sqrt(vx * vx + vy * vy)

            # Estimation distance
            D_h = (self.real_vehicle_height * self.focal_length) / box_h if box_h > 0 else float('inf')
            D_w = (self.real_vehicle_width * self.focal_length) / box_w if box_w > 0 else float('inf')
            distance = (D_h + D_w) / 2

            # 1️⃣ BBOX
            if self.display_boxes:
                detected_boxes.data.append(rtmaps.types.DrawingObject())
                detected_boxes.data[i].kind = 2
                detected_boxes.data[i].color = RGBTo32bitInt(r_c, g_c, b_c)
                detected_boxes.data[i].width = 3
                rect = rtmaps.types.Rectangle()
                rect.x1, rect.y1, rect.x2, rect.y2 = x1, y1, x2, y2
                detected_boxes.data[i].data = rect
                i += 1

            # 2️⃣ Flèche yaw
            if self.display_yaw:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                length = 50
                yaw_display = yaw - math.pi / 2
                tip_x = int(cx + length * math.cos(yaw_display))
                tip_y = int(cy + length * math.sin(yaw_display))
                detected_boxes.data.append(rtmaps.types.DrawingObject())
                detected_boxes.data[i].kind = 1
                detected_boxes.data[i].color = RGBTo32bitInt(r_c, g_c, b_c)
                detected_boxes.data[i].width = 2
                line = rtmaps.types.Line()
                line.x1, line.y1, line.x2, line.y2 = cx, cy, tip_x, tip_y
                detected_boxes.data[i].data = line
                i += 1

            # 3️⃣ Texte infos
            detected_boxes.data.append(rtmaps.types.DrawingObject())
            txt = rtmaps.types.Text()
            txt.text = f"Y:{(yaw*180/math.pi):.2f} S:{speed:.2f} D:{distance:.2f}m" if self.display_yaw else f"D:{distance:.2f}m"
            detected_boxes.data[i].data = txt
            i += 1

        self.write("detected_boxes", detected_boxes)
        self.write("nb_vehicles", nb_vehicles)

    def Death(self):
        """
        Fonction appelée à la destruction du composant.
        """
        pass
