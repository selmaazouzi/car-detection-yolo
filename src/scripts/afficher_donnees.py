import open3d as o3d
import numpy as np
import random
import cv2
import matplotlib.pyplot as plt
import os
import threading
import time
import json

def afficher_pcd():
    """
    Affiche une vue interactive d'un nuage de points 3D (.pcd).

    La fenêtre permet de sélectionner des points pour afficher leurs coordonnées.

    Utilise Open3D pour la visualisation.

    Instructions affichées dans la console pour la sélection des points.

    Affiche les coordonnées des points sélectionnés à la fermeture de la fenêtre.
    """
    pcd = o3d.io.read_point_cloud(f"{nom_fichier}.pcd")

    time.sleep(0.5)
    print(pcd)
    
    # Create a visualizer with editing capabilities
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window("3D Point Cloud - Click points to get coordinates")
    vis.add_geometry(pcd)
    
    # Set initial viewpoint
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.1, 0.1, 0.1])
    opt.point_size = 2.0
    
    # Run the visualizer
    print("Instructions:")
    print("- Left-click to select a point")
    print("- Shift+left-click for multiple points")
    print("- Press 'Q' to exit and see the coordinates of selected points")
    
    # Run the visualizer without parameters
    vis.run()
    
    # Get the indices of the picked points
    picked_indices = vis.get_picked_points()
    vis.destroy_window()
    
    # Display the coordinates of picked points
    if picked_indices:
        print("\nPicked Points Coordinates:")
        points = np.asarray(pcd.points)
        for idx in picked_indices:
            point = points[idx]
            print(f"Point {idx}: X={point[0]:.4f}, Y={point[1]:.4f}, Z={point[2]:.4f}")
    else:
        print("No points were picked.")

def thread_pcd():
    """
    Lance l'affichage du nuage de points 3D dans un thread séparé.

    Le thread est un daemon, il s'arrête automatiquement à la fin du programme.
    """
    thread_pcd = threading.Thread(target=afficher_pcd)
    thread_pcd.daemon = True
    thread_pcd.start()

def afficher_image_1():
    """
    Charge et affiche une image 2D au format JPG avec matplotlib.

    Lit l'image avec OpenCV, convertit les couleurs BGR en RGB, puis l'affiche.

    Utilise une pause pour s'assurer que la fenêtre est bien affichée avant de continuer.
    """
    image = cv2.imread(f"{nom_fichier}.jpg", -1)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure("Image 2D", figsize=(10, 10))
    plt.imshow(image)
    plt.title(f"Image: {nom_fichier}")

    # Display the figure without blocking and make sure it's fully rendered
    plt.draw()
    plt.pause(1.0)  # Longer pause to ensure window is displayed

    # Make the window interactive before starting the 3D view
    plt.ion()  # Turn on interactive mode

    # Wait a bit to ensure image is fully displayed
    time.sleep(1.0)

def afficher_image_2():
    """
    Maintient la fenêtre matplotlib ouverte en désactivant le mode interactif.

    Appelle plt.show() pour bloquer jusqu'à la fermeture de la fenêtre.
    """
    plt.ioff()  # Turn off interactive mode
    plt.show()

def afficher_image():
    """
    Affiche l'image 2D en combinant les fonctions d'affichage et de maintien de la fenêtre.
    """
    afficher_image_1()
    afficher_image_2()

def afficher_json():
    """
    Charge et affiche le contenu d'un fichier JSON.

    Le fichier JSON est attendu sous le même nom que la variable `nom_fichier` avec extension .json.

    Affiche le contenu JSON dans la console.
    """
    with open(f"{nom_fichier}.json") as f:
        fichier_json = json.load(f)
    print(f"json : {fichier_json}")

def afficher_tout():
    """
    Lance l'affichage du nuage de points 3D.

    Cette fonction peut être étendue pour afficher d'autres éléments (image, JSON, etc.).
    """
    afficher_pcd()

if __name__ == "__main__":
    # Dossier du script en cours
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Parent du dossier actuel
    parent_dir = os.path.dirname(script_dir)
    parent_dir2 = os.path.dirname(parent_dir)
    # Construire le chemin complet pour récupérer depuis simulateur/donnees/donnees_simulateur
    target_dir = os.path.join(parent_dir2, "donnees", "donnees_simulateur")
    fichiers_interessants = [
        f"{target_dir}/2025-03-12 11_56_49.743957",
        f"{target_dir}/2025-03-12 11_55_56.866085",
        f"{target_dir}/2025-03-12 11_55_46.837202",
        f"{target_dir}/2025-03-12 11_53_28.328869"
    ]

    nom_fichier = fichiers_interessants[0]
    afficher_tout()
