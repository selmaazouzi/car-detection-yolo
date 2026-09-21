import os
import cv2
import json
import numpy as np
from tqdm import tqdm

from rclpy.serialization import deserialize_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from sensor_msgs.msg import Image
from autonoma_msgs.msg import GroundTruthArray
from cv_bridge import CvBridge
import rclpy

# === Paramètres ===
GT_TOPIC = "/FR4/v2v_ground_truth"
IMG_TOPIC = "/FR4/camera_middle"
TOLERANCE_SEC = 0.050

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
parent_dir2 = os.path.dirname(parent_dir)
OUT_DIR = os.path.join(parent_dir2, "donnees", "donnees_rosbag_v1")

BAG_PATH = "/home/barsot/Documents/rosbag2_2025_10_06-14_15_12_0.mcap"

bridge = CvBridge()

def load_ground_truths(bag_path: str, topic: str) -> list:
    """
    Lit tous les messages GroundTruthArray d'un rosbag donné, 
    retourne une liste de tuples (timestamp, message).

    Args:
        bag_path (str): Chemin vers le fichier rosbag (.mcap).
        topic (str): Nom du topic GT à lire.

    Returns:
        List[Tuple[float, GroundTruthArray]]: Liste de (timestamp en secondes, message GT).
    """
    rclpy.init()
    reader = SequentialReader()
    storage_opts = StorageOptions(uri=bag_path, storage_id="mcap")
    converter_opts = ConverterOptions("", "")
    reader.open(storage_opts, converter_opts)

    gt_msgs = []
    while reader.has_next():
        topic_name, data, _ = reader.read_next()
        if topic_name == topic:
            msg = deserialize_message(data, GroundTruthArray)
            timestamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            gt_msgs.append((timestamp, msg))

    return gt_msgs

def save_image_and_gt(timestamp: float, img_msg: Image, gt_msg: GroundTruthArray, output_dir: str):
    try:
        cv_image = bridge.imgmsg_to_cv2(img_msg, desired_encoding="bgr8")
    except Exception as e:
        print(f"❌ Erreur de conversion image : {e}")
        return False

    if len(gt_msg.vehicles) == 0:
        return False

    timestamp_str = f"{timestamp:.9f}"
    img_path = os.path.join(output_dir, f"{timestamp_str}.jpeg")
    json_path = os.path.join(output_dir, f"{timestamp_str}.json")

    cv2.imwrite(img_path, cv_image)

    vehicles_data = []
    for vehicle in gt_msg.vehicles:
        vehicles_data.append({
            "vx": vehicle.vx,
            "vy": vehicle.vy,
            "yaw": vehicle.yaw,
            "oppx": vehicle.del_x,
            "oppy": vehicle.del_y
        })

    with open(json_path, "w") as f:
        json.dump({"vehicles": vehicles_data}, f, indent=2)

    return True


def match_and_save_images(bag_path: str, gt_topic: str, img_topic: str, tolerance_sec: float, output_dir: str):
    """
    Parcourt un rosbag pour extraire et sauvegarder les paires images + ground truth,
    appariées temporellement selon une tolérance donnée.

    Args:
        bag_path (str): Chemin vers le fichier rosbag (.mcap).
        gt_topic (str): Nom du topic contenant les ground truths.
        img_topic (str): Nom du topic contenant les images.
        tolerance_sec (float): Tolérance max entre timestamps pour associer image et GT.
        output_dir (str): Dossier où sauvegarder les images et annotations.
    """
    print("📦 Lecture GT...")
    gt_msgs = load_ground_truths(bag_path, gt_topic)

    if len(gt_msgs) == 0:
        print("❌ Aucun GT trouvé.")
        return

    print(f"✅ {len(gt_msgs)} GT chargés")

    reader = SequentialReader()
    storage_opts = StorageOptions(uri=bag_path, storage_id="mcap")
    converter_opts = ConverterOptions("", "")
    reader.open(storage_opts, converter_opts)

    gt_times = np.array([t for t, _ in gt_msgs])
    used_gt_idx = set()
    n_saved = 0

    print("📷 Lecture images + appariement")
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic != img_topic:
            continue

        img_msg = deserialize_message(data, Image)
        img_time = img_msg.header.stamp.sec + img_msg.header.stamp.nanosec * 1e-9

        if len(gt_times) == 0:
            continue

        deltas = np.abs(gt_times - img_time)
        min_idx = np.argmin(deltas)

        if deltas[min_idx] < tolerance_sec and min_idx not in used_gt_idx:
            used_gt_idx.add(min_idx)
            gt_time, gt_msg = gt_msgs[min_idx]

            if save_image_and_gt(gt_time, img_msg, gt_msg, output_dir):
                n_saved += 1

    print(f"\n✅ Terminé : {n_saved} paires image+GT enregistrées.")


def main():
    """
    Fonction principale pour lancer le traitement d'extraction et appariement
    des images et ground truth depuis un rosbag.
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    match_and_save_images(BAG_PATH, GT_TOPIC, IMG_TOPIC, TOLERANCE_SEC, OUT_DIR)


if __name__ == "__main__":
    main()
