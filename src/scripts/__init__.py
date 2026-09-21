from .afficher_donnees import afficher_image, afficher_image_1, afficher_image_2, afficher_json, afficher_tout, thread_pcd
from .annotations_correction import load_camera_params, prepare_dirs, list_images, xyxy_to_yolo, filter_incorrect_images, correct_images_headless
from .calibration import parametres, point2d_en_point3d, calculer_K_depuis_fov, iteration_optimisee_solvePnP
from .creation_dataset_gt import convert_np_floats, DetectorWithGT, verify_matrices
from .creation_dataset_cnn import process_split
from .distance_computer import DistanceEstimator
from .kalman_tracking import TrackKalman, yolo_to_xyxy, associate_detections_to_trackers
from .split_dataset import dataset_splitter
from .dataset_rebalance import list_images_dir, get_label_path, move_file, rebalance_dataset, count_images_per_split, reorganize_annotations
# Retirer l'import au top-level de ce module lourd :
# from .extract_and_synchronize_gt_image_pairs import load_ground_truths, save_image_and_gt, match_and_save_images

# À la place, faire une fonction pour importer à la demande :
def import_extract_and_synchronize():
    from .extract_and_synchronize_gt_image_pairs import load_ground_truths, save_image_and_gt, match_and_save_images
    return load_ground_truths, save_image_and_gt, match_and_save_images

__all__ = ['afficher_image', 'afficher_image_1', 'afficher_image_2', 'afficher_json',
           'afficher_tout', 'thread_pcd','load_camera_params','prepare_dirs'
           'list_images', 'xyxy_to_yolo', 'filter_incorrect_images','correct_images_headless','parametres', 'point2d_en_point3d','calculer_K_depuis_fov',
           'iteration_optimisee_solvePnP', 'convert_np_floats', 'DetectorWithGT','process_split',
           'verify_matrices', 'DistanceEstimator',
           # on enlève aussi les 3 fonctions d'extract_and_synchronize du __all__ pour ne pas les exposer ici
           'TrackKalman', 'yolo_to_xyxy','associate_detections_to_trackers','dataset_splitter',
           'list_images_dir', 'get_label_path', 'move_file', 'rebalance_dataset','count_images_per_split', 'reorganize_annotations'] 

