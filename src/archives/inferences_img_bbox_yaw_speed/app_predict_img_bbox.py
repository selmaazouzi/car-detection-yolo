import nest_asyncio
nest_asyncio.apply()

import streamlit as st
from ultralytics import YOLO
import cv2
import math
import torch
from pathlib import Path
import shutil
import numpy as np
from src.archives.inferences_img_bbox_yaw_speed.models_yaw_img_bbox import YawSpeedRegressor_ResNet18, YawSpeedRegressor_MobileNetV3Small, YawSpeedRegressor_ConvNeXtSmall, YawSpeedRegressor_ConvNeXtTiny, YawSpeedRegressor_EfficientNetB0, YawSpeedRegressor_EfficientNetB1, YawSpeedRegressor_MobileNetV2


# ==== PARAMÈTRES POUR LA DISTANCE ====
REAL_VEHICLE_HEIGHT = 0.965  # m
REAL_VEHICLE_WIDTH = 1.920   # m
FOCAL_LENGTH = 960         # pixels (à ajuster selon ta caméra)

# Mapping nom de dossier → classe de modèle
MODEL_CLASSES = {
    "convnext_tiny": YawSpeedRegressor_ConvNeXtTiny,
    "efficientnet_b0": YawSpeedRegressor_EfficientNetB0,
    "mobilenet_v2": YawSpeedRegressor_MobileNetV2,
    "resnet18": YawSpeedRegressor_ResNet18,
    "mobilenet_v3_small": YawSpeedRegressor_MobileNetV3Small,
    "convnext_small": YawSpeedRegressor_ConvNeXtSmall,
    "efficientnet_b1": YawSpeedRegressor_EfficientNetB1,
}

def find_models(root_folder: Path):
    """
    Recherche tous les modèles entraînés dans un dossier donné.

    Args:
        root_folder (Path): Dossier racine où chercher les fichiers `best_model.pth`.

    Returns:
        list of tuple: Liste de tuples (nom_du_modele, chemin_du_best_pth), où :
                       - nom_du_modele (str) : nom du dossier parent contenant le modèle
                       - chemin_du_best_pth (Path) : chemin vers le fichier `best_model.pth`
    """
    models = []
    for pth_file in root_folder.rglob("best_model.pth"):
        model_name = pth_file.parent.name  # Nom du dossier parent
        models.append((model_name, pth_file))
    return models


def load_model_from_best(pth_path: Path, device="cpu"):
    """
    Charge un modèle PyTorch à partir d'un fichier `best_model.pth`.

    Args:
        pth_path (Path): Chemin vers le fichier `best_model.pth`.
        device (str, optional): Appareil pour charger le modèle ("cpu" ou "cuda"). Default: "cpu".

    Raises:
        ValueError: Si aucun modèle n'est associé au nom du dossier contenant le fichier.

    Returns:
        torch.nn.Module: Modèle PyTorch chargé et en mode évaluation.
    """
    model_name = pth_path.parent.name
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Aucun modèle associé au dossier {model_name}")

    model_class = MODEL_CLASSES[model_name]
    model = model_class()
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.eval()
    return model


def predict_and_save(model, yawspeed_model, img_path, output_dir, conf_threshold=0.3, device="cpu"):
    """
    Prédit l'orientation (yaw), la vitesse et la distance pour les objets détectés dans une image, 
    puis sauvegarde l'image annotée.

    Args:
        model: Modèle de détection d'objets (YOLO).
        yawspeed_model: Modèle de régression yaw/vitesse.
        img_path (Path): Chemin vers l'image d'entrée.
        output_dir (Path): Dossier où sauvegarder l'image annotée.
        conf_threshold (float, optional): Seuil de confiance pour les détections. Defaults to 0.3.
        device (str, optional): Device pour PyTorch ('cpu' ou 'cuda'). Defaults to 'cpu'.

    Returns:
        tuple:
            - bool: True si l'image a été traitée avec succès, False sinon.
            - str: Message d'état ou d'erreur.
            - list[dict] | None: Liste des prédictions avec les clés :
                - "yaw" (float): Angle yaw en degrés.
                - "speed" (float): Vitesse estimée en m/s.
                - "distance" (float): Distance estimée en mètres.
    """

    img = cv2.imread(str(img_path))
    if img is None:
        return False, f"Erreur chargement image {img_path}", None

    h, w = img.shape[:2]
    results = model(img, conf=conf_threshold)
    result = results[0]

    img_tensor = preprocess_for_yawspeed(img, device)
    predictions_info = []

    for box in result.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        box_w = x2 - x1
        box_h = y2 - y1

        bbox_norm = torch.tensor([
            (x1 + box_w / 2) / w,
            (y1 + box_h / 2) / h,
            box_w / w,
            box_h / h
        ], dtype=torch.float32).unsqueeze(0).to(device)

        yawspeed_model.to(device)
        img_tensor = img_tensor.to(device)
        bbox_norm = bbox_norm.to(device)

        with torch.no_grad():
            sin_yaw, cos_yaw, vx, vy = yawspeed_model(img_tensor, bbox_norm).cpu().numpy().flatten()

        yaw = math.atan2(sin_yaw, cos_yaw) * 180 / math.pi
        speed = math.sqrt(vx**2 + vy**2)

        D_h = (REAL_VEHICLE_HEIGHT * FOCAL_LENGTH) / box_h if box_h > 0 else float('inf')
        D_w = (REAL_VEHICLE_WIDTH * FOCAL_LENGTH) / box_w if box_w > 0 else float('inf')
        distance = (D_h + D_w) / 2

        predictions_info.append({"yaw": yaw, "speed": speed, "distance": distance})

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID {cls} | Y:{yaw:.1f}° S:{speed:.1f}m/s D:{distance:.1f}m"
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    out_path = output_dir / img_path.name
    cv2.imwrite(str(out_path), img)
    return True, f"Image sauvegardée : {out_path}", predictions_info


def preprocess_for_yawspeed(img, device):
    """
    Prépare une image pour le modèle yaw/speed : conversion en tenseur PyTorch et normalisation.

    Args:
        img (np.ndarray): Image en format HxWxC (BGR ou RGB).
        device (str): Appareil cible ("cpu" ou "cuda").

    Returns:
        torch.Tensor: Image normalisée prête pour le modèle, shape [1, 3, H, W].
    """
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return img_tensor.unsqueeze(0).to(device)


def taille_sort_key(t):
    """
    Retourne une clé de tri pour ordonner les modèles selon leur taille.

    Args:
        t (str): Taille du modèle, parmi ["nano", "small", "medium", "large", "xlarge"].

    Returns:
        int: Valeur de tri associée à la taille. Si taille inconnue, retourne 100.
    """
    order = {"nano": 0, "small": 1, "medium": 2, "large": 3, "xlarge": 4}
    return order.get(t, 100)



def main():
    st.title("Module d'inférence Détection Angle Vitesse Distance")
    st.markdown("""
            ---
            Si tu souhaites tester comment les images sont annotées,  
            [clique ici pour ouvrir l'app Annotation](http://localhost:8501)  
            """)
    TYPES = ["small-data-finetuned", "all-rosbag-finetuned", "all-rosbag-from-scratch"]
    type_data = st.selectbox("Type de données", TYPES, index=0)
    root_dir = Path("models")
    base_model_dir = root_dir / type_data

    epoch_dirs = [d for d in base_model_dir.iterdir() if d.is_dir()]
    if not epoch_dirs:
        st.warning(f"Aucun dossier trouvé dans {base_model_dir}.")
        return

    selected_epoch_dir = st.selectbox("Nombre d'epochs", epoch_dirs, format_func=lambda d: d.name)

    version_dirs = [d for d in selected_epoch_dir.iterdir() if d.is_dir()]
    if not version_dirs:
        st.warning(f"Aucune version trouvée dans {selected_epoch_dir}.")
        return

    version = st.selectbox("Version du modèle", sorted([d.name for d in version_dirs]))
    selected_version_dir = selected_epoch_dir / version

    pt_files = list(selected_version_dir.glob("*.pt"))
    if not pt_files:
        st.warning(f"Aucun .pt trouvé dans {selected_version_dir}.")
        return

    tailles = sorted([f.stem for f in pt_files], key=taille_sort_key)
    taille = st.selectbox("Taille du modèle", tailles)

    model_path = selected_version_dir / f"{taille}.pt"
    st.text_input("Modèle YOLO", str(model_path), disabled=True)


    root_models_folder = Path("models/yaw_speed_bis")
    available_models = find_models(root_models_folder)
    model_names = [name for name, _ in available_models]

    selected_name = st.selectbox("Choisir un modèle", model_names)
    selected_path = dict(available_models)[selected_name]

    # Affichage (disabled mais on garde le chemin complet)
    st.text_input("Chemin complet", str(selected_path), disabled=True)

    conf_threshold = st.slider("Seuil de confiance", 0.0, 1.0, 0.3, 0.05)

    gpu_available = torch.cuda.is_available()
    if gpu_available:
        device = st.radio("Device", ["cpu", "cuda"])
    else:
        device = "cpu"
        st.text("GPU non disponible, utilisation forcée du CPU")

    st.write("---")

    uploaded_files = st.file_uploader("Uploader images", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    input_dir = st.text_input("Ou dossier d'images")

    output_dir = Path("src/tools/app_streamlit/output_predictions_visualization")
    output_dir.mkdir(parents=True, exist_ok=True)

    col_pred, col_refresh = st.columns([4, 1])
    with col_pred:
        run_inference = st.button("▶️ Prédire et sauvegarder")
    with col_refresh:
        refresh = st.button("🔄", help="Réinitialiser l'affichage", use_container_width=True)

    if refresh:
        st.session_state.current_img_idx = 0

    if run_inference:
        if not model_path.exists():
            st.error(f"Modèle non trouvé : {model_path}")
            return
        if not selected_path.exists():
            st.error(f"Modèle yaw/speed non trouvé : {selected_path}")
            return

        # Charger YOLO
        if "model" not in st.session_state or st.session_state.model_path != str(model_path):
            st.session_state.model = YOLO(model_path)
            st.session_state.model_path = str(model_path)

        if "yawspeed_model" not in st.session_state:
            st.session_state.yawspeed_model = load_model_from_best(selected_path, device=device)

        model = st.session_state.model
        yawspeed_model = st.session_state.yawspeed_model

        st.session_state.predictions_per_image = {}

        images_to_process = []
        temp_folder = Path("src/tools/app_streamlit/temp_uploads")
        temp_folder.mkdir(exist_ok=True)

        if uploaded_files:
            for uploaded_file in uploaded_files:
                temp_path = temp_folder / uploaded_file.name
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                images_to_process.append(temp_path)
        elif input_dir:
            p = Path(input_dir)
            if not p.exists() or not p.is_dir():
                st.error(f"Dossier invalide : {input_dir}")
                return
            images_to_process.extend([f for f in p.glob("*") if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")])
        else:
            st.error("Merci de fournir au moins une image ou un dossier.")
            return

        progress_bar = st.progress(0)
        for i, img_path in enumerate(images_to_process, start=1):
            success, msg, infos = predict_and_save(model, yawspeed_model, img_path, output_dir, conf_threshold, device=device)
            st.session_state.predictions_per_image[img_path.name] = infos
            st.write(f"[{i}/{len(images_to_process)}] {msg}")
            progress_bar.progress(i / len(images_to_process))

        if uploaded_files:
            shutil.rmtree(temp_folder)

        st.success(f"Traitement terminé ! Images sauvegardées dans {output_dir}")

    # Galerie
    st.write("---")
    st.header("🖼️ Visualisation + Données")

    predicted_imgs = sorted([f for f in output_dir.glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not predicted_imgs:
        st.info("Aucune image prédite trouvée.")
        return

    if 'current_img_idx' not in st.session_state:
        st.session_state.current_img_idx = 0
    st.session_state.current_img_idx = min(st.session_state.current_img_idx, len(predicted_imgs) - 1)

    col1, col2, col3 = st.columns([1, 6, 1])
    with col1:
        if st.button("⬅️", use_container_width=True):
            st.session_state.current_img_idx = max(0, st.session_state.current_img_idx - 1)
    with col3:
        if st.button("➡️", use_container_width=True):
            st.session_state.current_img_idx = min(len(predicted_imgs) - 1, st.session_state.current_img_idx + 1)

    current_img = predicted_imgs[st.session_state.current_img_idx]
    col_img, col_data = st.columns([3, 1])

    with col_img:
        st.image(str(current_img), caption=current_img.name, use_container_width=True)

    with col_data:
        infos = st.session_state.predictions_per_image.get(current_img.name, [])
        if infos:
            for idx, pred in enumerate(infos, start=1):
                st.markdown(f"**Objet {idx}**")
                st.text_input("Angle (°)", f"{pred['yaw']:.1f}", disabled=True)
                st.text_input("Vitesse (m/s)", f"{pred['speed']:.2f}", disabled=True)
                st.text_input("Distance (m)", f"{pred['distance']:.2f}", disabled=True)
        else:
            st.info("Aucune donnée disponible pour cette image.")


if __name__ == "__main__":
    main()
