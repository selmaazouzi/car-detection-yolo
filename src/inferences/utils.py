import numpy as np
import torch


# -------- Interface Générique --------
class BaseDetector:
    """
    Classe de base pour les détecteurs d'objets.

    Description:
        Cette classe définit l'interface standard pour tous les détecteurs.
        Les classes dérivées doivent implémenter la méthode `detect`.

    Méthodes à implémenter:
        - detect(frame) : retourne les boxes, scores et classes d'une image.
    """
    def detect(self, frame):
        """
        Détecte les objets dans une image.

        Args:
            frame (np.ndarray): Image sur laquelle effectuer la détection.

        Returns:
            tuple: (boxes, scores, classes)
                - boxes (np.ndarray): coordonnées des boîtes [x1, y1, x2, y2].
                - scores (np.ndarray): confiance pour chaque détection.
                - classes (np.ndarray): classe prédite pour chaque détection.
        """
        raise NotImplementedError("La méthode detect doit être implémentée par la classe dérivée.")


# -------- Implémentation YOLO --------
from ultralytics import YOLO

class YoloDetector(BaseDetector):
    """
    Détecteur d'objets utilisant YOLO.

    Args:
        weights (str): Chemin vers le fichier de poids YOLO (.pt).
        device (str): Dispositif de calcul ("cuda" ou "cpu").

    Description:
        - Charge le modèle YOLO.
        - Met le modèle en mode évaluation.
    """
    def __init__(self, weights, device):
        self.model = YOLO(weights)
        self.model.to(device).eval()

    def detect(self, frame):
        """
        Détecte les objets dans une image en utilisant YOLO.

        Args:
            frame (np.ndarray): Image à analyser.

        Returns:
            tuple: (boxes, scores, classes)
                - boxes (np.ndarray): coordonnées [x1, y1, x2, y2].
                - scores (np.ndarray): score de confiance pour chaque bbox.
                - classes (np.ndarray): classes prédites pour chaque bbox.
        """
        results = self.model(frame)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        classes = results.boxes.cls.cpu().numpy()
        return boxes, scores, classes


def load_detector(mode, model_path, device):
    """
    Charge un détecteur d'objets en fonction du mode choisi.

    Args:
        mode (str): Nom du détecteur (seul "yolo" est pris en charge).
        model_path (str): Chemin vers le fichier de poids du modèle.
        device (str): Dispositif de calcul ("cuda" ou "cpu").

    Returns:
        BaseDetector: Instance du détecteur correspondant.

    Raises:
        ValueError: Si le mode de détecteur n'est pas reconnu.

    Description:
        - "yolo" : instancie YoloDetector.
    """
    if mode == "yolo":
        return YoloDetector(model_path, device)
    raise ValueError(f"Mode de détecteur inconnu : {mode}")
