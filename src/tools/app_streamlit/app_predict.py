import nest_asyncio
nest_asyncio.apply()

import streamlit as st
from ultralytics import YOLO
import torch
from pathlib import Path
import shutil
import cv2
import math

from src.rtmaps_detection.models_yaw_speed_distance import (
    YawSpeedDistRegressor_ConvNeXtTiny,
    YawSpeedDistRegressor_EfficientNetB0,
    YawSpeedDistRegressor_MobileNetV2,
    YawSpeedDistRegressor_ResNet18,
)

# Mapping nom de dossier → classe de modèle
MODEL_CLASSES = {
    "convnext_tiny": YawSpeedDistRegressor_ConvNeXtTiny,
    "efficientnet_b0": YawSpeedDistRegressor_EfficientNetB0,
    "mobilenet_v2": YawSpeedDistRegressor_MobileNetV2,
    "resnet18": YawSpeedDistRegressor_ResNet18,
}


def find_models(root_folder: Path):
    """
    Liste tous les modèles 'best_model.pth' présents dans les sous-dossiers d'un dossier racine.

    Args:
        root_folder (Path): Dossier racine contenant les modèles.

    Returns:
        list of tuple: Liste de tuples (nom_dossier, chemin_complet_model).
    """
    models = []
    for pth_file in root_folder.rglob("best_model.pth"):
        model_name = pth_file.parent.name
        models.append((model_name, pth_file))
    return models


def load_model_from_best(pth_path: Path, device="cpu"):
    """
    Charge un modèle YawSpeedDist depuis un fichier .pth.

    Args:
        pth_path (Path): Chemin vers le fichier .pth.
        device (str): 'cpu' ou 'cuda'.

    Returns:
        torch.nn.Module: Modèle chargé et en mode évaluation.
    """
    model_name = pth_path.parent.name
    if model_name not in MODEL_CLASSES:
        raise ValueError(f"Aucun modèle associé au dossier {model_name}")
    model_class = MODEL_CLASSES[model_name]
    model = model_class()
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.eval()
    return model


def preprocess_for_yawspeed(img, device):
    """
    Prépare une image pour le modèle YawSpeedDist.

    Args:
        img (np.ndarray): Image BGR chargée par OpenCV.
        device (str): 'cpu' ou 'cuda'.

    Returns:
        torch.Tensor: Tensor de l'image prêt pour l'inférence.
    """
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return img_tensor.unsqueeze(0).to(device)


def predict_and_save(yolo_model, yawspeed_model, img_path, output_dir, conf_threshold=0.3, device="cpu"):
    """
    Fait la détection avec YOLO et l'inférence Yaw/Speed/Distance, puis sauvegarde l'image annotée.

    Args:
        yolo_model: Modèle YOLO chargé.
        yawspeed_model: Modèle YawSpeedDist chargé.
        img_path (Path): Chemin vers l'image.
        output_dir (Path): Dossier de sortie.
        conf_threshold (float): Seuil de confiance YOLO.
        device (str): 'cpu' ou 'cuda'.

    Returns:
        tuple: (success (bool), message (str), predictions_info (list of dict))
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return False, f"Erreur chargement image {img_path}", None

    h, w = img.shape[:2]
    results = yolo_model(img, conf=conf_threshold)
    result = results[0]

    img_tensor = preprocess_for_yawspeed(img, device)
    predictions_info = []

    for box in result.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        box_w, box_h = x2 - x1, y2 - y1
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
            outputs = yawspeed_model(img_tensor, bbox_norm).cpu().numpy().flatten()
        sin_yaw, cos_yaw, vx, vy, distance = outputs
        yaw = math.atan2(sin_yaw, cos_yaw) * 180 / math.pi
        predictions_info.append({"yaw": yaw, "vx": vx, "vy":vy, "distance": distance})

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID {cls} | Y:{yaw:.1f}° VX:{vx:.1f}m/s VY:{vy:.1f}m/s D:{distance:.1f}m"
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    out_path = output_dir / img_path.name
    cv2.imwrite(str(out_path), img)
    return True, f"Image sauvegardée : {out_path}", predictions_info


def taille_sort_key(t):
    """
    Fonction de tri pour les tailles de modèles.

    Args:
        t (str): Taille du modèle.

    Returns:
        int: Ordre de tri.
    """
    order = {"nano": 0, "small": 1, "medium": 2, "large": 3, "xlarge": 4}
    return order.get(t, 100)


def main():
    """
    Interface Streamlit principale pour l'inférence et l'affichage des résultats.
    """
    st.title("Module d'inférence Détection Angle Vitesse Distance")
    st.markdown("""
        ---
        Si tu souhaites tester comment les images sont annotées,  
        [clique ici pour ouvrir l'app Annotation](http://127.0.0.1:8501)
    """)

    # --- Sélection des modèles ---
    type_yolo = st.selectbox("Type de données YOLO", [
        "small-data-finetuned", "all-rosbag-finetuned", "all-rosbag-from-scratch",
        "yolo_corrected_annotations", "yolo_corrected_annotations_v2"
    ])
    root_dir = Path("models")
    base_model_dir = root_dir / type_yolo
    epoch_dirs = [d for d in base_model_dir.iterdir() if d.is_dir()]
    if not epoch_dirs: st.warning(f"Aucun dossier trouvé dans {base_model_dir}"); return
    selected_epoch_dir = st.selectbox("Nombre d'epochs", epoch_dirs, format_func=lambda d: d.name)
    version_dirs = [d for d in selected_epoch_dir.iterdir() if d.is_dir()]
    if not version_dirs: st.warning(f"Aucune version trouvée dans {selected_epoch_dir}"); return
    version = st.selectbox("Version du modèle", sorted([d.name for d in version_dirs]))
    selected_version_dir = selected_epoch_dir / version
    pt_files = list(selected_version_dir.glob("*.pt"))
    if not pt_files: st.warning(f"Aucun .pt trouvé dans {selected_version_dir}"); return
    tailles = sorted([f.stem for f in pt_files], key=taille_sort_key)
    taille = st.selectbox("Taille du modèle", tailles)
    model_path = selected_version_dir / f"{taille}.pt"
    st.text_input("Modèle YOLO", str(model_path), disabled=True)

    # --- Sélection modèle YawSpeedDist ---
    type_ysd = st.selectbox("Type de données Yaw/Speed/Distance", [
        "yaw_speed_dist", "yaw_speed_dist_corrected", "yaw_speed_dist_corrected_v2"
    ])
    root_models_folder = Path("models") / type_ysd
    available_models = find_models(root_models_folder)
    model_names = [name for name, _ in available_models]
    selected_name = st.selectbox("Choisir un modèle Yaw/Speed/Distance", model_names)
    selected_path = dict(available_models)[selected_name]
    st.text_input("Chemin complet", str(selected_path), disabled=True)

    conf_threshold = st.slider("Seuil de confiance YOLO", 0.0, 1.0, 0.3, 0.05)
    device = "cuda" if torch.cuda.is_available() and st.radio("Device", ["cpu", "cuda"]) == "cuda" else "cpu"

    # --- Upload ---
    uploaded_files = st.file_uploader("Uploader images", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    input_dir = st.text_input("Ou dossier d'images")
    output_dir = Path("src/tools/app_streamlit/output_predictions_visualization")
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Initialisation des modèles dans session_state ---
    if "yolo_model" not in st.session_state:
        st.session_state.yolo_model = YOLO(model_path)
    if "yawspeed_model" not in st.session_state:
        st.session_state.yawspeed_model = load_model_from_best(selected_path, device=device)
    if "predictions_per_image" not in st.session_state:
        st.session_state.predictions_per_image = {}
    if "messages_per_image" not in st.session_state:
        st.session_state.messages_per_image = {}

    # --- Liste images à traiter ---
    images_to_process = []
    temp_folder = Path("src/tools/app_streamlit/temp_uploads")
    temp_folder.mkdir(exist_ok=True)
    if uploaded_files:
        for uploaded_file in uploaded_files:
            temp_path = temp_folder / uploaded_file.name
            with open(temp_path, "wb") as f: f.write(uploaded_file.getbuffer())
            images_to_process.append(temp_path)
    elif input_dir:
        p = Path(input_dir)
        if not p.exists() or not p.is_dir(): st.error(f"Dossier invalide : {input_dir}"); return
        images_to_process.extend([f for f in p.glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
    else:
        st.error("Merci de fournir au moins une image ou un dossier."); return

    # --- Boutons ---
    col_pred, col_refresh = st.columns([4, 1])
    with col_pred:
        run_inference = st.button("▶️ Prédire et sauvegarder")
    with col_refresh:
        refresh = st.button("Arrêter avant la fin", use_container_width=True)
        if refresh: st.session_state.current_img_idx = 0

    # --- Inférence ---
    if run_inference:
        progress_bar = st.progress(0)
        for i, img_path in enumerate(images_to_process, start=1):
            success, msg, infos = predict_and_save(
                st.session_state.yolo_model,
                st.session_state.yawspeed_model,
                img_path,
                output_dir,
                conf_threshold,
                device=device
            )
            st.session_state.predictions_per_image[img_path.name] = infos
            st.session_state.messages_per_image[img_path.name] = msg
            progress_bar.progress(i / len(images_to_process))
        if uploaded_files: shutil.rmtree(temp_folder)
        st.success(f"Traitement terminé ! Images sauvegardées dans {output_dir}")

    # --- Galerie et affichage des résultats ---
    st.write("---")
    st.header("Visualisation")
    predicted_imgs = sorted([f for f in output_dir.glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not predicted_imgs: st.info("Aucune image prédite trouvée."); return

    if "current_img_idx" not in st.session_state:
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
        if current_img.name not in st.session_state.predictions_per_image:
            st.session_state.predictions_per_image[current_img.name] = None

        infos = st.session_state.predictions_per_image.get(current_img.name)
        if infos is None:
            st.info("🕓 En cours de traitement...")
        elif not infos:
            st.info(st.session_state.messages_per_image.get(current_img.name, "Aucune donnée disponible."))
        else:
            for idx, pred in enumerate(infos, start=1):
                st.markdown(f"**Objet {idx}**")
                st.text_input("Angle (°)", f"{pred['yaw']:.1f}", disabled=True)
                st.text_input("Vx (m/s)", f"{pred['vx']:.2f}", disabled=True)
                st.text_input("Vy (m/s)", f"{pred['vy']:.2f}", disabled=True)
                st.text_input("Distance (m)", f"{pred['distance']:.2f}", disabled=True)


if __name__ == "__main__":
    main()
