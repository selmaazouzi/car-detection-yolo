import pytest
import numpy 
from unittest.mock import patch, MagicMock
from src.inferences.utils import YoloDetector, BaseDetector, load_detector  # adapte le chemin si besoin

# ---------------- Fixtures ----------------
@pytest.fixture
def dummy_frame():
    """Crée une image noire pour tests."""
    return numpy.zeros((1080, 1920, 3), dtype=numpy.uint8)

@pytest.fixture
def yolo_detector():
    """Crée un YoloDetector avec le modèle YOLO complètement mocké."""
    with patch("src.inferences.utils.YOLO") as MockYOLO:
        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.eval.return_value = None

        # Mock de la sortie YOLO
        result_mock = MagicMock()

        # boxes.xyxy
        boxes_mock = MagicMock()
        boxes_mock.cpu.return_value.numpy.return_value = numpy.array([[10, 20, 30, 40]])
        result_mock.boxes.xyxy = boxes_mock

        # boxes.conf
        conf_mock = MagicMock()
        conf_mock.cpu.return_value.numpy.return_value = numpy.array([0.9])
        result_mock.boxes.conf = conf_mock

        # boxes.cls
        cls_mock = MagicMock()
        cls_mock.cpu.return_value.numpy.return_value = numpy.array([0])
        result_mock.boxes.cls = cls_mock

        # L'appel du modèle retourne la liste avec result_mock
        mock_model_instance.__call__ = MagicMock(return_value=[result_mock])
        MockYOLO.return_value = mock_model_instance

        detector = YoloDetector(weights="dummy.pt", device="cpu")
        yield detector

# ---------------- Tests BaseDetector ----------------
def test_base_detector_not_implemented(dummy_frame):
    """BaseDetector doit lever NotImplementedError si detect n'est pas implémenté."""
    detector = BaseDetector()
    with pytest.raises(NotImplementedError):
        detector.detect(dummy_frame)

# ---------------- Tests load_detector ----------------
def test_load_detector_yolo():
    """Teste que load_detector renvoie un YoloDetector avec le mock YOLO."""
    with patch("src.inferences.utils.YOLO") as MockYOLO:
        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.eval.return_value = None
        MockYOLO.return_value = mock_model_instance

        detector = load_detector("yolo", "dummy.pt", device="cpu")
        assert isinstance(detector, YoloDetector)

def test_load_detector_invalid_mode():
    """Teste que load_detector lève ValueError pour un mode inconnu."""
    with pytest.raises(ValueError):
        load_detector("unknown_mode", "dummy.pt", "cpu")
