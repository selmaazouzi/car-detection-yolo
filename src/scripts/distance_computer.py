import os
import ast
import json
import math
import numpy as np
import cv2
from ultralytics import YOLO
from dotenv import load_dotenv
from glob import glob
import matplotlib.pyplot as plt

class DistanceEstimator:
    """
    Classe pour estimer la distance d'objets détectés dans des images à l'aide d'un modèle YOLO et
    de la calibration de la caméra (matrices K, R, t).

    Attributs:
        image_dir (str): Répertoire contenant les images à traiter.
        model_path (str): Chemin vers le modèle YOLO.
        output_dir (str): Répertoire où sauvegarder les résultats (plots, logs, images annotées).
        real_height (float): Hauteur réelle de l'objet en mètres.
        max_images (int): Nombre maximum d'images à traiter.
        conf_threshold (float): Seuil de confiance pour la détection YOLO.
        K (np.ndarray): Matrice de calibration intrinsèque de la caméra.
        R (np.ndarray): Matrice de rotation de la caméra.
        t (np.ndarray): Vecteur de translation de la caméra.
        focal_length (float): Focale en pixels extraite de la matrice K.
        model (YOLO): Modèle YOLO chargé.
    """

    def __init__(self, image_dir, model_path, output_dir,
                 real_height=0.965, max_images=300, conf_threshold=0.25):
        """
        Initialise le pipeline d'estimation de distance en chargeant la calibration et le modèle.

        Args:
            image_dir (str): Répertoire contenant les images d'entrée.
            model_path (str): Chemin vers le fichier du modèle YOLO.
            output_dir (str): Répertoire où enregistrer les résultats.
            real_height (float, optional): Hauteur réelle de l'objet en mètres. Par défaut 0.965.
            max_images (int, optional): Nombre maximum d'images à traiter. Par défaut 300.
            conf_threshold (float, optional): Seuil de confiance YOLO. Par défaut 0.25.
        """
        self.image_dir = image_dir
        self.model_path = model_path
        self.output_dir = output_dir
        self.real_height = real_height
        self.max_images = max_images
        self.conf_threshold = conf_threshold

        # Charger K, R, t depuis .env
        load_dotenv()
        K_str = os.getenv("K")
        R_str = os.getenv("R")
        t_str = os.getenv("t")

        if not (K_str and R_str and t_str):
            raise ValueError("Les matrices K, R ou le vecteur t sont manquants dans le fichier .env")

        self.K = np.array(ast.literal_eval(K_str))
        self.R = np.array(ast.literal_eval(R_str))
        self.t = np.array(ast.literal_eval(t_str)).reshape((3, 1))
        self.focal_length = self.K[1][1]  # focal length en pixels

        os.makedirs(self.output_dir, exist_ok=True)

        # Charger le modèle YOLO
        self.model = YOLO(self.model_path)


    def list_images(self):
        """
        Liste les chemins des images dans le répertoire d'entrée, filtrées par extension.

        Returns:
            list[str]: Liste triée des chemins d'images (jpg, jpeg, png) limitée à max_images.
        """
        image_paths = sorted(glob(os.path.join(self.image_dir, "*.*")))
        image_paths = [p for p in image_paths if p.lower().endswith(('.jpg', '.png', '.jpeg'))]
        return image_paths[:self.max_images]


    def predict_distances(self):
        """
        Lance la prédiction YOLO sur les images listées et calcule la distance estimée de l'objet
        à partir des bounding boxes détectées et des paramètres de calibration.

        Retourne également les erreurs par rapport à la distance réelle fournie dans les fichiers JSON.

        Returns:
            dict: Dictionnaire contenant
                - errors (list[float]): Liste des erreurs de distance.
                - real_distances (list[float]): Distances réelles extraites des fichiers JSON.
                - estimated_distances (list[float]): Distances estimées par la méthode.
                - image_names (list[str]): Noms de fichiers correspondants.
        """
        image_paths = self.list_images()
        if not image_paths:
            raise RuntimeError("Aucune image trouvée dans le dossier spécifié.")

        results = self.model.predict(
            source=image_paths,
            conf=self.conf_threshold,
            save=False,
            save_txt=False,
            stream=False
        )

        errors = []
        real_distances = []
        estimated_distances = []
        image_names = []

        for img_path, result in zip(image_paths, results):
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            json_path = os.path.join(self.image_dir, base_name + ".json")

            if not os.path.exists(json_path):
                print(f"[!] JSON non trouvé pour {base_name}")
                continue

            with open(json_path, "r") as f:
                gt = json.load(f)
                oppx = gt.get("oppx")
                oppy = gt.get("oppy")

            if oppx is None or oppy is None:
                print(f"[!] oppx/oppy manquants dans {json_path}")
                continue

            image = cv2.imread(img_path)
            if image is None:
                print(f"[!] Impossible de lire l'image {img_path}")
                continue

            h_img, w_img = image.shape[:2]

            if len(result.boxes) == 0:
                print(f"[!] Aucune détection pour {base_name}")
                continue

            best_box = result.boxes[result.boxes.conf.argmax()]
            x_center_norm, y_center_norm, w_norm, h_norm = best_box.xywh[0].tolist()
            x_center = x_center_norm * w_img
            y_center = y_center_norm * h_img
            bbox_height = h_norm * h_img

            if bbox_height == 0:
                print(f"[!] Hauteur bbox nulle pour {base_name}")
                continue

            # Calcul distance Z à partir de la hauteur réelle et hauteur bbox
            Z = (self.focal_length * self.real_height) / bbox_height

            x_cam = (x_center - self.K[0][2]) * Z / self.K[0][0]
            y_cam = (y_center - self.K[1][2]) * Z / self.K[1][1]
            point_cam = np.array([x_cam, y_cam, Z]).reshape(3, 1)

            estimated_distance = np.linalg.norm(point_cam)
            real_distance = math.sqrt(oppx**2 + oppy**2)
            error = abs(estimated_distance - real_distance)

            errors.append(error)
            real_distances.append(real_distance)
            estimated_distances.append(estimated_distance)
            image_names.append(base_name)

            print(f"[✓] {base_name}: estimée={estimated_distance:.2f} m, réelle={real_distance:.2f} m, erreur={error:.2f} m")

        return {
            "errors": errors,
            "real_distances": real_distances,
            "estimated_distances": estimated_distances,
            "image_names": image_names,
            "image_paths": image_paths
        }


    def plot_errors(self, errors):
        """
        Trace et sauvegarde un graphique de l'erreur de distance par image.

        Args:
            errors (list[float]): Liste des erreurs de distance.
        """
        plt.figure(figsize=(12, 6))
        plt.plot(range(1, len(errors) + 1), errors, marker='o', linestyle='-', color='r')
        plt.xlabel("Index image")
        plt.ylabel("Erreur (m)")
        plt.title("Erreur de distance (GT vs prédiction)")
        plt.grid(True)
        plt.tight_layout()

        plot_path = os.path.join(self.output_dir, "distance_error_plot.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"[INFO] Graphique des erreurs sauvegardé dans : {plot_path}")


    def plot_comparison(self, real_distances, estimated_distances):
        """
        Trace et sauvegarde un graphique comparant les distances réelles et estimées.

        Args:
            real_distances (list[float]): Distances réelles.
            estimated_distances (list[float]): Distances estimées.
        """
        plt.figure(figsize=(12, 6))
        plt.plot(range(1, len(real_distances) + 1), real_distances, marker='o', linestyle='-', color='g', label='Distance réelle')
        plt.plot(range(1, len(estimated_distances) + 1), estimated_distances, marker='o', linestyle='-', color='b', label='Distance estimée')
        plt.xlabel("Index image")
        plt.ylabel("Distance (m)")
        plt.title("Comparaison Distance réelle vs Distance estimée")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plot_path = os.path.join(self.output_dir, "distance_comparison_plot.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"[INFO] Graphique de comparaison sauvegardé dans : {plot_path}")


    def log_top_errors(self, errors, estimated_distances, real_distances, image_paths, n=20):
        """
        Identifie les n images avec la plus grande erreur et sauvegarde un log textuel.

        Args:
            errors (list[float]): Liste des erreurs.
            estimated_distances (list[float]): Distances estimées.
            real_distances (list[float]): Distances réelles.
            image_paths (list[str]): Chemins des images.
            n (int, optional): Nombre d'images à lister. Par défaut 20.
        """
        sorted_indices = sorted(range(len(errors)), key=lambda i: errors[i], reverse=True)
        top_indices = sorted_indices[:n]
        top_image_paths = [image_paths[i] for i in top_indices]
        top_image_names = [os.path.splitext(os.path.basename(p))[0] for p in top_image_paths]

        log_path = os.path.join(self.output_dir, f"top_{n}_errors_log.txt")
        with open(log_path, "w") as f:
            f.write(f"Top {n} des images avec la plus grande erreur :\n")
            for rank, idx in enumerate(top_indices, 1):
                line = f"{rank}. {top_image_names[rank-1]} - Erreur: {errors[idx]:.2f} m, Estimée: {estimated_distances[idx]:.2f} m, Réelle: {real_distances[idx]:.2f} m\n"
                print(line, end="")
                f.write(line)

        print(f"\n[INFO] Logs sauvegardés dans : {log_path}")
        return top_image_paths


    def annotate_top_images(self, top_image_paths):
        """
        Relance la prédiction YOLO sur les images avec les plus grandes erreurs pour générer
        des images annotées sauvegardées dans le dossier de sortie.

        Args:
            top_image_paths (list[str]): Liste des chemins d'images à annoter.
        """
        for img_path in top_image_paths:
            self.model.predict(
                source=img_path,
                conf=self.conf_threshold,
                save=True,
                save_txt=False,
                save_conf=True,
                stream=False,
                project=self.output_dir,
                exist_ok=True,
            )


if __name__ == "__main__":
    # Paramètres
    IMAGE_DIR = "donnees/donnees_simulateur_split/test"
    MODEL_PATH = "models/all-rosbag-finetuned/100/v8/nano.pt"
    OUTPUT_DIR = f"runs/finetuned/yolo_runs/predict/100/v8/yolov8n/predict/distances"

    estimator = DistanceEstimator(
        image_dir=IMAGE_DIR,
        model_path=MODEL_PATH,
        output_dir=OUTPUT_DIR,
        real_height=0.965,
        max_images=300,
        conf_threshold=0.25
    )

    results = estimator.predict_distances()
    estimator.plot_errors(results["errors"])
    estimator.plot_comparison(results["real_distances"], results["estimated_distances"])

    top_images = estimator.log_top_errors(
        results["errors"],
        results["estimated_distances"],
        results["real_distances"],
        results["image_paths"],
        n=20
    )
    estimator.annotate_top_images(top_images)
