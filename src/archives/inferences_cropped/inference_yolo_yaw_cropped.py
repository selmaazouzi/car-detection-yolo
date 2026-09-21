import rtmaps.types
from rtmaps.base_component import BaseComponent
import rtmaps.core as rt
import numpy as np
import math
import random
import torch
import torchvision.transforms as T
from ultralytics import YOLO

# Import du modèle YawSpeed
try:
    # Cas où le projet est vu comme package (Sphinx / Poetry)
    from src.archives.inferences_cropped.models_yaw_cropped import YawSpeedRegressor_img_ResNet18

except ImportError:
    # Cas RTMaps (exécuté sans notion de package)
    from models_yaw_cropped import (
        YawSpeedRegressor_img_ResNet18,   
    )

classNames = ["f1car"]

def RGBTo32bitInt_img(r, g, b):
    """
    Convertit une couleur RGB en entier 32 bits.

    Parameters
    ----------
    r : int
        Composante rouge (0–255).
    g : int
        Composante verte (0–255).
    b : int
        Composante bleue (0–255).

    Returns
    -------
    int
        Entier 32 bits représentant la couleur.
    """
    return int('%02x%02x%02x' % (r, g, b), 16)


class rtmaps_python_cropped(BaseComponent):
    """
    Composant RTMaps pour la détection et l'estimation de yaw/vitesse
    sur des images de voitures de F1.

    Ce composant utilise deux modèles :
    - YOLO pour la détection de véhicules,
    - Un régresseur ResNet18 pour l'estimation du yaw et de la vitesse.

    Attributs
    ---------
    model : YOLO
        Modèle de détection YOLO chargé depuis un fichier `.pt`.
    yawspeed_model : torch.nn.Module
        Modèle PyTorch chargé pour prédire le yaw et la vitesse.
    preprocess : torchvision.transforms.Compose
        Pipeline de prétraitement des crops avant passage dans le modèle yaw/vitesse.
    myDevice : str | int
        Dispositif utilisé ("cpu" ou ID du GPU).
    confidence : float
        Seuil de confiance pour YOLO.
    colors : list[list[int]]
        Couleurs aléatoires attribuées aux classes détectées.
    """

    def __init__(self):
        """Initialise le composant et ses propriétés RTMaps."""
        BaseComponent.__init__(self)

    def Dynamic(self):
        """
        Déclare dynamiquement les propriétés, entrées et sorties du composant.

        - Propriétés : chemin des poids YOLO, poids du modèle yaw/vitesse,
          seuil de confiance, utilisation GPU.
        - Entrées : image en entrée (`IPL_IMAGE`).
        - Sorties : nombre de véhicules détectés, objets graphiques (bboxes, flèches, texte).
        """
        self.add_property("model", "YOLO .pt", rtmaps.types.FILE)
        self.add_property("yaw_speed_model", "YawSpeed .pth", rtmaps.types.FILE)
        self.add_property("confidence", 0.85)
        self.add_property("useGPU", True)

        self.add_input("in", rtmaps.types.IPL_IMAGE)

        self.add_output("nb_vehicles", rtmaps.types.AUTO)
        self.add_output("detected_boxes", rtmaps.types.DRAWING_OBJECT, buffer_size=50)

    def Birth(self):
        """
        Initialisation du composant (appelée au démarrage du scénario RTMaps).

        - Configure l'utilisation GPU si disponible.
        - Charge les modèles YOLO et yaw/vitesse.
        - Prépare les transformations d'images.
        """
        useGPU = self.properties["useGPU"].data
        self.myDevice = 'cpu'
        if useGPU and torch.cuda.is_available():
            torch.cuda.set_device(0)
            self.myDevice = 0
            print("GPU is available and being used")
        else:
            print("Using CPU only")

        # Charger YOLO
        self.weight = self.properties["model"].data
        self.model = YOLO(self.weight)
        self.confidence = self.properties["confidence"].data

        self.colors = [[random.randint(0, 255) for _ in range(3)] for _ in classNames]

        # Charger YawSpeed
        yaw_speed_weights = self.properties["yaw_speed_model"].data
        self.yawspeed_model = YawSpeedRegressor_img_ResNet18()
        self.yawspeed_model.load_state_dict(torch.load(yaw_speed_weights, map_location=self.myDevice))
        self.yawspeed_model.to(self.myDevice)
        self.yawspeed_model.eval()

        # Transform pour YawSpeed
        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def Core(self):
        """
        Boucle principale (appelée à chaque cycle RTMaps).

        - Applique YOLO sur l'image en entrée.
        - Pour chaque bbox détectée, recadre et applique le modèle yaw/vitesse.
        - Produit en sortie :
            * un compteur de véhicules,
            * une liste d'objets graphiques (rectangles, flèches directionnelles, texte yaw/speed).
        """
        img = self.inputs["in"].ioelt.data.image_data
        results = self.model.predict(np.array(img), device=self.myDevice, stream=False, conf=self.confidence)[0]

        detected_boxes = rtmaps.types.Ioelt()
        detected_boxes.data = []
        nb_vehicles = 0
        i = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls == 0:
                    nb_vehicles += 1

                r_c, g_c, b_c = self.colors[cls]
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Clamp coords
                h, w = img.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                # Crop pour yaw_speed
                crop = img[y1:y2, x1:x2]
                yaw, speed = 0.0, 0.0
                if crop.size > 0:
                    input_tensor = self.preprocess(crop).unsqueeze(0).to(self.myDevice)
                    with torch.no_grad():
                        sin_yaw, cos_yaw, vx, vy = self.yawspeed_model(input_tensor).cpu().numpy().flatten()
                    yaw = math.atan2(sin_yaw, cos_yaw)
                    speed = math.sqrt(vx * vx + vy * vy)

                # 1️⃣ Rectangle bbox
                detected_boxes.data.append(rtmaps.types.DrawingObject())
                detected_boxes.data[i].kind = 2  # Rectangle
                detected_boxes.data[i].color = RGBTo32bitInt_img(r_c, g_c, b_c)
                detected_boxes.data[i].width = 3
                detected_boxes.data[i].data = rtmaps.types.Rectangle()
                detected_boxes.data[i].data.x1 = x1
                detected_boxes.data[i].data.y1 = y1
                detected_boxes.data[i].data.x2 = x2
                detected_boxes.data[i].data.y2 = y2
                i += 1

                # 2️⃣ Flèche yaw
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                length = 50
                yaw_display = yaw - math.pi / 2
                tip_x = int(cx + length * math.cos(yaw_display))
                tip_y = int(cy + length * math.sin(yaw_display))

                detected_boxes.data.append(rtmaps.types.DrawingObject())
                detected_boxes.data[i].kind = 1  # Ligne
                detected_boxes.data[i].color = RGBTo32bitInt_img(r_c, g_c, b_c)
                detected_boxes.data[i].width = 2
                detected_boxes.data[i].data = rtmaps.types.Line()
                detected_boxes.data[i].data.x1 = cx
                detected_boxes.data[i].data.y1 = cy
                detected_boxes.data[i].data.x2 = tip_x
                detected_boxes.data[i].data.y2 = tip_y
                i += 1

                # 3️⃣ Texte yaw/speed
                detected_boxes.data.append(rtmaps.types.DrawingObject())
                detected_boxes.data[i].kind = 5  # Texte
                detected_boxes.data[i].color = RGBTo32bitInt_img(r_c, g_c, b_c)
                detected_boxes.data[i].width = 1
                detected_boxes.data[i].data = rtmaps.types.Text()
                detected_boxes.data[i].data.x = x1
                detected_boxes.data[i].data.y = max(0, y1 - 10)
                detected_boxes.data[i].data.text = f"Yaw:{yaw:.2f} Speed:{speed:.1f}"
                i += 1

        self.write("detected_boxes", detected_boxes)
        self.write("nb_vehicles", nb_vehicles)

    def Death(self):
        """Nettoyage éventuel (appelé à l'arrêt du scénario RTMaps)."""
        pass
