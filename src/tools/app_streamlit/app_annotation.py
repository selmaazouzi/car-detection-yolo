import streamlit as st
import tempfile
import os
import shutil
import cv2
import numpy as np
import logging
from dotenv import load_dotenv
import ast

from src.scripts.creation_dataset_gt import DetectorWithGT

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

K = np.array(ast.literal_eval(os.getenv("K")))
D = np.array(ast.literal_eval(os.getenv("D")))
R = np.array(ast.literal_eval(os.getenv("R")))
t = np.array(ast.literal_eval(os.getenv("t")))


def list_images_in_folders(base_folder, subfolders):
    """
    Liste toutes les images présentes dans des sous-dossiers spécifiques.

    Args:
        base_folder (str): Le dossier racine contenant les sous-dossiers.
        subfolders (list of str): Liste des noms de sous-dossiers à explorer.

    Returns:
        list of str: Liste triée des chemins complets des images trouvées.
                     Les extensions prises en charge sont : .jpg, .jpeg, .png.
    """
    exts = [".jpg", ".jpeg", ".png"]
    all_images = []
    for sub in subfolders:
        folder = os.path.join(base_folder, sub)
        if not os.path.exists(folder):
            continue
        files = [os.path.join(folder, f) for f in os.listdir(folder)
                 if os.path.splitext(f)[1].lower() in exts]
        all_images.extend(files)
    return sorted(all_images)


def load_and_display_image(image_path):
    """
    Charge une image depuis un chemin donné et l'affiche via Streamlit.

    Args:
        image_path (str): Chemin vers l'image à charger.

    Returns:
        bool: True si l'image a été chargée et affichée avec succès, False sinon.
    """
    img = cv2.imread(image_path)
    if img is None:
        st.error(f"Impossible de lire l'image : {image_path}")
        return False
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    st.image(img, use_container_width=True)
    return True


def launch_annotation(raw_dir, annotated_dir):
    """
    Lance le processus d'annotation automatique d'un dataset d'images.

    Crée un dossier temporaire pour stocker les images, labels et images annotées,
    utilise un détecteur avec GT (ground truth) pour traiter le dataset, puis copie
    les images annotées dans le dossier final spécifié.

    Args:
        raw_dir (str): Dossier contenant les images brutes à annoter.
        annotated_dir (str): Dossier où les images annotées seront stockées.

    Returns:
        dict: Résultats retournés par `DetectorWithGT.process_dataset`.
    """
    temp_dir = tempfile.mkdtemp(prefix="f1_annotations_")
    output_root_images = os.path.join(temp_dir, "images")
    output_root_labels_yolo = os.path.join(temp_dir, "labels")
    output_root_labels_coco = os.path.join(temp_dir, "labels", "coco")
    output_root_annotated = os.path.join(temp_dir, "annotated")


    os.makedirs(output_root_images, exist_ok=True)
    os.makedirs(output_root_labels_yolo, exist_ok=True)
    os.makedirs(output_root_labels_coco, exist_ok=True)
    os.makedirs(output_root_annotated, exist_ok=True)

    detector = DetectorWithGT(K, D, R, t)
    results = detector.process_dataset(
        input_root_dir=raw_dir,
        output_root_images=output_root_images,
        output_root_labels_yolo=output_root_labels_yolo,
        output_root_labels_coco=output_root_labels_coco,
        output_root_annotated=output_root_annotated
    )
    if not os.path.exists(annotated_dir):
        os.makedirs(annotated_dir)
    for root, dirs, files in os.walk(output_root_annotated):
        for f in files:
            src = os.path.join(root, f)
            relative_path = os.path.relpath(src, output_root_annotated)
            dst = os.path.join(annotated_dir, relative_path)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    return results



def main():
    st.title("Annotation automatique")
    st.markdown("""
        ---
        Si tu souhaites tester la prédiction sur les images,  
        [clique ici pour ouvrir l'app Prédiction](http://127.0.0.1:8502)
        """)
    ANNOTATED_DIR = "datasets/annotated/dataset_annote_gt/"
    BASE_RAW_DIR = "datasets/dataset_gt/images"
    SUBFOLDERS = ["train", "val", "test"]

    if "index" not in st.session_state:
        st.session_state["index"] = 0
    if "show_annotation" not in st.session_state:
        st.session_state["show_annotation"] = False

    if not os.path.exists(ANNOTATED_DIR):
        with st.spinner("Dossier annoté absent, lancement de l'annotation automatique..."):
            launch_annotation(BASE_RAW_DIR, ANNOTATED_DIR)
        st.success("Annotation automatique terminée.")

    image_files = list_images_in_folders(BASE_RAW_DIR, SUBFOLDERS)
    if len(image_files) == 0:
        st.warning(f"Aucune image trouvée dans les dossiers {', '.join([os.path.join(BASE_RAW_DIR, s) for s in SUBFOLDERS])}.")
        return

    # Limiter l'index
    if st.session_state["index"] >= len(image_files):
        st.session_state["index"] = 0
    if st.session_state["index"] < 0:
        st.session_state["index"] = 0

    # Navigation et bouton au-dessus, sur une même ligne
    col1, col2, col3 = st.columns([1,1,1])
    with col1:
        if st.button("←") and st.session_state["index"] > 0:
            st.session_state["index"] -= 1
    with col2:
        if st.button("Afficher/Cacher annotation"):
            st.session_state["show_annotation"] = not st.session_state["show_annotation"]
    with col3:
        if st.button("→") and st.session_state["index"] < len(image_files) - 1:
            st.session_state["index"] += 1

    current_image_path = image_files[st.session_state["index"]]

    # Affichage images une au-dessus de l'autre, pleine largeur
    st.write(f"Image brute ({st.session_state['index'] + 1}/{len(image_files)}): {os.path.basename(current_image_path)}")
    load_and_display_image(current_image_path)

    if st.session_state["show_annotation"]:
        relative_path = os.path.relpath(current_image_path, BASE_RAW_DIR)
        annotated_image_path = os.path.join(ANNOTATED_DIR, relative_path)
        if os.path.exists(annotated_image_path):
            st.write("Image annotée :")
            load_and_display_image(annotated_image_path)
        else:
            st.warning("Image annotée introuvable.")
    else:
        st.info("Annotation cachée.")

if __name__ == "__main__":
    main()
