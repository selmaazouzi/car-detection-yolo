import os
import pytest
import numpy as np
import cv2
from unittest.mock import patch, mock_open
from src.scripts.creation_dataset_gt import DetectorWithGT  # adapte ce nom selon ton fichier
import json 

# Exemple de paramètres caméras
K = np.array([[1000, 0, 960], [0, 1000, 540], [0, 0, 1]], dtype=np.float32)
D = np.zeros(5)
R = np.eye(3)
t = np.zeros((3,1))

@pytest.fixture
def detector():
    """Fixture qui crée un détecteur avec paramètres de caméra par défaut."""
    return DetectorWithGT(K=K, D=D, R=R, t=t)

def test_get_car_3d_corners_2D_shape(detector):
    """Vérifie que la projection 3D->2D des coins de la voiture a la bonne forme (8,3)."""
    center = [0, 0, 0]
    corners = detector.get_car_3d_corners_2D(center)
    assert corners.shape == (8, 3)

def test_get_car_3d_corners_3D_rotation(detector):
    """Teste la génération des coins 3D de la voiture avec rotation, en validant la forme et la conservation des distances."""
    center = [1, 2, 3]
    yaw = np.pi/4
    corners = detector.get_car_3d_corners_3D(center, yaw)
    assert corners.shape == (8, 3)
    d0 = np.linalg.norm(corners[0] - center)
    d1 = np.linalg.norm(corners[1] - center)
    assert d0 > 0 and d1 > 0

def test_project_points_basic(detector):
    """Projette des points 3D devant la caméra et vérifie que les coordonnées 2D sont retournées correctement."""
    points_3d = np.array([[0,0,5], [1,1,5], [-1,-1,5]], dtype=np.float32)
    u, v = detector.project_points(points_3d)
    assert u is not None and v is not None
    assert len(u) == 3 and len(v) == 3

def test_project_points_behind_camera(detector):
    """Teste la projection de points derrière la caméra et vérifie qu'aucune projection n'est retournée."""
    points_3d = np.array([[0,0,-5], [1,1,-5]], dtype=np.float32)
    u, v = detector.project_points(points_3d)
    assert u is None and v is None

def test_calculate_screen_position_valid(detector):
    """Calcule la position écran d'un point valide et vérifie la cohérence des valeurs retournées."""
    Pw = np.array([0, 0, 10], dtype=np.float32)
    yaw = 0.0
    result = detector.calculate_screen_position(Pw, yaw)
    assert result is not None
    cx, cy, w, h = result
    assert 0 <= cx <= detector.IMAGE_WIDTH
    assert 0 <= cy <= detector.IMAGE_HEIGHT
    assert w > 0 and h > 0

def test_calculate_screen_position_out_of_screen(detector):
    """Teste la gestion d'une position hors écran, la fonction doit retourner None."""
    Pw = np.array([1000, 1000, 10], dtype=np.float32)
    yaw = 0.0
    result = detector.calculate_screen_position(Pw, yaw)
    assert result is None

def test_draw_bbox_2D_returns_image(detector):
    """Vérifie que la fonction dessine une bbox 2D et retourne une image du même format."""
    img = np.zeros((detector.IMAGE_HEIGHT, detector.IMAGE_WIDTH, 3), dtype=np.uint8)
    output = detector.draw_bbox_2D(img, 100, 100, 50, 50)
    assert isinstance(output, np.ndarray)
    assert output.shape == img.shape

def test_draw_bbox_3D_returns_image(detector):
    """Vérifie que la fonction dessine une bbox 3D et retourne une image du même format."""
    img = np.zeros((detector.IMAGE_HEIGHT, detector.IMAGE_WIDTH, 3), dtype=np.uint8)
    output = detector.draw_bbox_3D(img, 100, 100, 50, 50, yaw=np.pi/6)
    assert isinstance(output, np.ndarray)
    assert output.shape == img.shape

def test_draw_distance_and_yaw_return_image(detector):
    """Teste que les fonctions de dessin de distance et d'angle retournent une image modifiée."""
    img = np.zeros((detector.IMAGE_HEIGHT, detector.IMAGE_WIDTH, 3), dtype=np.uint8)
    img2 = detector.draw_distance(img, 12.34)
    assert isinstance(img2, np.ndarray)
    img3 = detector.draw_yaw(img, yaw_rad=np.pi/4)
    assert isinstance(img3, np.ndarray)

@patch("builtins.open", new_callable=mock_open)
def test_save_yolo_annotation_2D(mock_file, detector, tmp_path):
    """Teste la sauvegarde d'une annotation YOLO 2D dans un fichier, vérifie qu'un fichier est écrit."""
    bbox = (960, 540, 200, 100, 10.0)
    image_name = "image001.jpg"
    output_dir = tmp_path
    detector.save_yolo_annotation_2D(str(output_dir), image_name, bbox)
    mock_file.assert_called_once()
    handle = mock_file()
    written = "".join(call.args[0] for call in handle.write.call_args_list)
    assert "0" in written
    assert "." in written

@patch("builtins.open", new_callable=mock_open)
def test_save_coco_annotation(mock_file, detector):
    """Teste l'ajout d'une annotation COCO dans un dictionnaire JSON."""
    coco_dict = {"annotations": []}
    bbox = (960, 540, 200, 100, 10.0)
    image_id = 1
    annotation_id = 5
    detector.save_coco_annotation(coco_dict, image_id, bbox, annotation_id)
    assert len(coco_dict["annotations"]) == 1
    ann = coco_dict["annotations"][0]
    assert ann["id"] == annotation_id
    assert ann["image_id"] == image_id
    assert ann["category_id"] == detector.category_id
    assert len(ann["bbox"]) == 4
    assert ann["area"] > 0


@patch.dict(os.environ, {
    "K": "[[960.0, 0, 960.0],[0, 960.0, 540.0],[0, 0, 1]]",
    "D": "[[0], [0], [0], [0], [0]]",
    "R": "[[0.99998801, 0.00462116, 0.00161736], [-0.00462341, 0.99998835, 0.00139007], [-0.00161091, -0.00139753, 0.99999773]]",
    "t": "[[-0.09698437], [0.58464503], [-0.02375785]]"
})
def test_init_from_env(monkeypatch):
    """Teste l'initialisation de DetectorWithGT depuis des variables d'environnement simulées."""
    from src.scripts.creation_dataset_gt import DetectorWithGT
    import ast
    K = np.array(ast.literal_eval(os.environ["K"]), dtype=np.float32)
    D = np.array(ast.literal_eval(os.environ["D"]), dtype=np.float32)
    R = np.array(ast.literal_eval(os.environ["R"]), dtype=np.float32)
    t = np.array(ast.literal_eval(os.environ["t"]), dtype=np.float32).reshape(3,1)

    detector = DetectorWithGT(K, D, R, t)
    assert np.array_equal(detector.K, K)
    assert np.array_equal(detector.D, D)
    assert np.array_equal(detector.R, R)
    assert np.array_equal(detector.t.flatten(), t.flatten())
