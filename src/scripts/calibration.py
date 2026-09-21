import cv2
import numpy as np
import json
import os

def parametres(image_path, points2d, points3d):
    """
    Calcule les paramètres intrinsèques et extrinsèques de la caméra à partir d'images et de correspondances 2D-3D.

    Args:
        image_path (str): Chemin vers l'image utilisée pour obtenir la taille.
        points2d (np.ndarray): Points 2D (image) de forme (1, N, 2).
        points3d (np.ndarray): Points 3D (monde) correspondants de forme (1, N, 3).

    Returns:
        tuple: 
            - K (np.ndarray): Matrice intrinsèque 3x3.
            - D (np.ndarray): Coefficients de distorsion (5x1).
            - R (np.ndarray): Matrice de rotation 3x3 (extrinsèque).
            - t (np.ndarray): Vecteur de translation 3x1 (extrinsèque).

    Description:
        Cette fonction utilise cv2.calibrateCamera pour estimer les paramètres intrinsèques et extrinsèques
        de la caméra à partir des correspondances points3d - points2d. Elle initialise la matrice K avec une
        focale estimée comme la largeur de l'image et centre principal au centre de l'image. Les coefficients
        de distorsion sont initialisés à zéro.
    """
    image = cv2.imread(image_path, -1)
    hauteur, largeur = image.shape[:2]
    taille_image = (largeur, hauteur)

    distance_focale = largeur
    centre_image = (largeur / 2, hauteur / 2)
    K_estimee = np.array([
        [distance_focale, 0, centre_image[0]],
        [0, distance_focale, centre_image[1]],
        [0, 0, 1]
    ], dtype=np.float32)

    coeffs_dist_init = np.zeros((5, 1), dtype=np.float32)
    calibration_flags = cv2.CALIB_USE_INTRINSIC_GUESS + cv2.CALIB_FIX_PRINCIPAL_POINT

    _, K, D, rvecs, tvecs = cv2.calibrateCamera(
        points3d, points2d, taille_image, K_estimee, coeffs_dist_init, flags=calibration_flags
    )

    R, _ = cv2.Rodrigues(rvecs[0])
    t = tvecs[0]
    return K, D, R, t


def point2d_en_point3d(point2d, Z_cam, K, D, R, t):
    """
    Convertit un point image 2D en coordonnées 3D dans le repère monde.

    Args:
        point2d (tuple): Coordonnées (x, y) du point dans l'image.
        Z_cam (float): Profondeur supposée du point dans le repère caméra.
        K (np.ndarray): Matrice intrinsèque de la caméra (3x3).
        D (np.ndarray): Coefficients de distorsion (5x1).
        R (np.ndarray): Matrice de rotation extrinsèque 3x3.
        t (np.ndarray): Vecteur de translation extrinsèque 3x1.

    Returns:
        tuple:
            - pt_sans_correction (np.ndarray): Point 3D estimé sans correction de distorsion.
            - pt_avec_correction (np.ndarray): Point 3D estimé avec correction de distorsion.

    Description:
        La fonction projette le point 2D vers le 3D en utilisant l'inverse de la matrice intrinsèque,
        la profondeur fournie et les paramètres extrinsèques. Elle calcule deux versions du point 3D,
        avec et sans correction des distorsions optiques.
    """
    x, y = point2d
    point_homogene = np.array([[x], [y], [1]], dtype=np.float32)
    K_inv = np.linalg.inv(K)
    point_normalise = np.dot(K_inv, point_homogene) * Z_cam
    pt_sans_correction = np.dot(R.T, point_normalise - t)

    point_undistorted = cv2.undistortPoints(np.array([[point2d]], dtype=np.float32), K, D)
    x_norm, y_norm = point_undistorted[0][0]
    point_camera = np.array([[x_norm * Z_cam], [y_norm * Z_cam], [Z_cam]], dtype=np.float32)
    pt_avec_correction = np.dot(R.T, point_camera - t)

    return pt_sans_correction.flatten(), pt_avec_correction.flatten()


def calculer_K_depuis_fov(image_path, fov_horizontal_deg):
    """
    Calcule la matrice intrinsèque K à partir du champ de vision (FOV) horizontal.

    Args:
        image_path (str): Chemin vers l'image pour obtenir ses dimensions.
        fov_horizontal_deg (float): Champ de vision horizontal en degrés.

    Returns:
        tuple:
            - K (np.ndarray): Matrice intrinsèque 3x3 calculée.
            - (fx, fy) (tuple): Focales en pixels sur x et y.
            - (cx, cy) (tuple): Coordonnées du centre principal.
            - (w, h) (tuple): Largeur et hauteur de l'image.

    Description:
        La focale est calculée à partir du FOV horizontal donné en utilisant la largeur de l'image,
        en supposant que fx = fy. Le centre principal est placé au centre de l'image.
    """
    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    fov_rad = np.deg2rad(fov_horizontal_deg)
    fx = fy = (w / 2) / np.tan(fov_rad / 2)
    cx, cy = w / 2, h / 2
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return K, (fx, fy), (cx, cy), (w, h)


def iteration_optimisee_solvePnP(points3d, points2d, K, D, rvec_init, tvec_init, max_iter=10, tol=1e-9):
    """
    Optimise itérativement la rotation et la translation (rvec, tvec) pour minimiser l'erreur de reprojection.

    Args:
        points3d (np.ndarray): Points 3D du monde (Nx3).
        points2d (np.ndarray): Points 2D dans l'image (Nx2).
        K (np.ndarray): Matrice intrinsèque 3x3.
        D (np.ndarray): Coefficients de distorsion (5x1).
        rvec_init (np.ndarray): Vecteur de rotation initial (3x1).
        tvec_init (np.ndarray): Vecteur de translation initial (3x1).
        max_iter (int, optional): Nombre maximal d'itérations. Par défaut 10.
        tol (float, optional): Tolérance pour l'arrêt basé sur la différence d'erreur. Par défaut 1e-9.

    Returns:
        tuple:
            - R (np.ndarray): Matrice de rotation optimisée 3x3.
            - tvec (np.ndarray): Vecteur de translation optimisé 3x1.
            - rvec (np.ndarray): Vecteur de rotation optimisé 3x1.

    Description:
        La fonction utilise cv2.solvePnPRefineLM pour affiner la pose caméra,
        en itérant jusqu'à convergence ou atteinte du nombre maximal d'itérations.
        A chaque itération, l'erreur moyenne de reprojection est affichée.
    """
    rvec, tvec = rvec_init.copy(), tvec_init.copy()

    def erreur_reprojection(points3d, points2d, rvec, tvec, K, D):
        imgpts_proj, _ = cv2.projectPoints(points3d, rvec, tvec, K, D)
        imgpts_proj = imgpts_proj.reshape(-1, 2)
        return np.linalg.norm(points2d.reshape(-1, 2) - imgpts_proj, axis=1).mean()

    erreur_prec = erreur_reprojection(points3d, points2d, rvec, tvec, K, D)
    for i in range(max_iter):
        rvec, tvec = cv2.solvePnPRefineLM(points3d, points2d, K, D, rvec, tvec)
        erreur_actu = erreur_reprojection(points3d, points2d, rvec, tvec, K, D)
        print(f"Iter {i+1}: erreur reprojection = {erreur_actu:.6f}")
        if abs(erreur_prec - erreur_actu) < tol:
            break
        erreur_prec = erreur_actu

    R, _ = cv2.Rodrigues(rvec)
    return R, tvec, rvec

if __name__ == "__main__":
    # --- Données d'entrée ---

    points2d = np.array([
        [219, 390], [300, 388], [320, 384], [738, 348], [288, 338], [764, 348], [807, 349], [850, 350],
        [893, 350], [936, 350], [979, 351], [1022, 351], [1065, 352], [721, 348], [678, 347], [635, 346],
        [592, 345], [550, 344], [506, 343], [250, 337], [207, 336], [164, 335], [121, 333], [79, 332],
        [36, 332], [55, 432], [55, 362]
    ], dtype=np.float32).reshape(1, -1, 2)

    points3d = np.array([
        [15.0522, 8.9555, -0.5906], [15.6046, 7.4572, -0.6320], [18.4983, 8.5991, -0.5302], [63.3325, -9.0171, 1.2754],
        [63.0569, 34.4992, 2.2192], [61.4072, -11.2386, 1.1352], [61.4643, -15.0163, 1.0792], [61.4450, -19.1880, 1.0965],
        [61.5091, -23.3811, 1.1164], [61.4676, -27.2633, 1.0049], [61.4364, -31.2685, 0.8811], [61.4938, -35.2292, 0.8259],
        [61.5481, -39.1301, 0.7424], [61.4228, -7.1022, 1.2052], [61.4103, -3.0320, 1.3549], [61.3855, 0.8264, 1.3637],
        [61.3986, 4.6863, 1.4288], [61.3356, 8.9190, 1.5495], [61.3495, 12.8608, 2.1150], [61.1892, 36.6748, 2.2883],
        [61.1921, 40.8754, 2.3172], [61.1246, 44.9945, 2.4065], [61.1806, 48.7155, 2.6055], [61.1170, 52.7913, 2.9061],
        [61.1502, 56.6128, 2.6525], [10.6505, 8.2284, -0.8460], [10.6645, 8.2084, 0.0234]
    ], dtype=np.float32).reshape(1, -1, 3)

    point2d = (270, 383)  # Point 2D cible

    # Chargement image et JSON
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    parent_dir2 = os.path.dirname(parent_dir)
    target_dir = os.path.join(parent_dir2, "donnees", "donnees_simulateur")

    filename = "2025-03-12 11_56_49.743957.jpg"
    basename = os.path.splitext(filename)[0]
    image_path = os.path.join(target_dir, basename + ".jpg")
    json_path = os.path.join(target_dir, basename + ".json")

    with open(json_path) as f:
        fichier_json = json.load(f)

    point_reel = (fichier_json["oppx"], fichier_json["oppy"], 0)
    X = point_reel[0]  # Profondeur supposée

    # Calibration automatique avec calibrateCamera
    K1, D1, R1, t1 = parametres(image_path, points2d, points3d)
    pt_sans_corr1, pt_avec_corr1 = point2d_en_point3d(point2d, X, K1, D1, R1, t1)

    print("----- K arbitraire (calibrateCamera) -----")
    print(f"K:\n{K1}\n\nR:\n{R1}\n\nt:\n{t1.flatten()}\n\nD:\n{D1.flatten()}\n")
    print(f"Sans correction: {pt_sans_corr1}\nAvec correction: {pt_avec_corr1}\nRéel: {point_reel}\n")

    # Calibration via FOV connu
    K2, _, _, _ = calculer_K_depuis_fov(image_path, fov_horizontal_deg=90)
    D2 = np.zeros((5, 1), dtype=np.float32)

    success, rvec, t2 = cv2.solvePnP(points3d, points2d, K2, D2, flags=cv2.SOLVEPNP_ITERATIVE)
    R2, _ = cv2.Rodrigues(rvec)
    pt_sans_corr2, pt_avec_corr2 = point2d_en_point3d(point2d, X, K2, D2, R2, t2)

    print("----- K défini par FOV -----")
    print(f"K:\n{K2}\n\nR:\n{R2}\n\nt:\n{t2.flatten()}\n\nD:\n{D2.flatten()}\n")
    print(f"Sans correction: {pt_sans_corr2}\nAvec correction: {pt_avec_corr2}\nRéel: {point_reel}")