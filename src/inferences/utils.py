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


# -------- Implémentation RTMDet --------
class RTMDetDetector(BaseDetector):
    """
    Détecteur d'objets utilisant RTMDet via MMDetection.

    Args:
        config (str): Chemin vers le fichier de configuration MMDetection.
        checkpoint (str): Chemin vers le fichier de poids du modèle.
        device (str): Dispositif de calcul ("cuda" ou "cpu").

    Description:
        - Initialise le modèle RTMDet.
        - Patch torch.load pour forcer `weights_only=False` (compatibilité MMDetection).
    """
    def __init__(self, config, checkpoint, device):
        from mmdet.apis import init_detector
        import torch

        # Patch torch.load pour forcer weights_only=False
        _orig_torch_load = torch.load
        def torch_load_weights_only_false(*args, **kwargs):
            kwargs["weights_only"] = False
            return _orig_torch_load(*args, **kwargs)
        torch.load = torch_load_weights_only_false

        self.model = init_detector(config, checkpoint, device=device)

    def detect(self, frame):
        """
        Détecte les objets dans une image en utilisant RTMDet.

        Args:
            frame (np.ndarray): Image à analyser.

        Returns:
            tuple: (boxes, scores, classes)
                - boxes (np.ndarray): coordonnées [x1, y1, x2, y2].
                - scores (np.ndarray): score de confiance pour chaque bbox.
                - classes (np.ndarray): classes prédites pour chaque bbox.

        Remarques:
            - Si le résultat est un DetDataSample, utilise pred_instances pour récupérer les bbox.
            - Retourne des arrays vides si aucune instance détectée.
        """
        from mmdet.apis import inference_detector
        result = inference_detector(self.model, frame)
        boxes, scores, classes = [], [], []

        if hasattr(result, 'pred_instances'):
            instances = result.pred_instances
            if instances is not None:
                boxes = instances.bboxes.cpu().numpy()
                scores = instances.scores.cpu().numpy()
                classes = instances.labels.cpu().numpy()

        return np.array(boxes), np.array(scores), np.array(classes)


# -------- Choix du détecteur --------
def load_detector(mode, model_path, device, config=None):
    """
    Charge un détecteur d'objets en fonction du mode choisi.

    Args:
        mode (str): "yolo" ou "rtmdet".
        model_path (str): Chemin vers le fichier de poids du modèle.
        device (str): Dispositif de calcul ("cuda" ou "cpu").
        config (str, optionnel): Chemin vers le fichier de config (pour RTMDet).

    Returns:
        BaseDetector: Instance du détecteur correspondant.

    Raises:
        ValueError: Si le mode de détecteur n'est pas reconnu.

    Description:
        - "yolo" : instancie YoloDetector.
        - "rtmdet" : instancie RTMDetDetector avec config et checkpoint.
    """
    if mode == "yolo":
        return YoloDetector(model_path, device)
    elif mode == "rtmdet":
        return RTMDetDetector(config, model_path, device)
    else:
        raise ValueError("Mode de détecteur inconnu")
