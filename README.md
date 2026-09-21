# **Auteur : BARSOT Thomas**

# Architecture 

**A2RL_Stage**

-> **archives** : Contient des essais de modification de pipeline intégrale d'ultralytics et une ancienne méthode d'entraînement pour le modèle d'angle et vitesse

-> **datasets** : Contient la génération du ou des datasets
    *-> dataset_gt*
        *-> data.yaml*

-> **docs** : Contient la génération de la documentation

-> **donnees** : Contient les données brutes (images + gt) ainsi que les données triées par split (train val test) après génération depuis un rosbag.
    *-> donnees_simulateur*
    *-> donnees_rosbag*
    Rosbags disponibles ici : [donnees](https://drive.google.com/drive/folders/1tDTZJ4tbTgOXvOvEiYSra2Pkr0AXQri-?usp=sharing)

-> **models** : Contient tous les modèles de détection entraînés ainsi que les modèles de prédiction d'angle et viteses
    *-> .pt*
    *-> .pth*
    Ils sont disponibles ici : [models](https://drive.google.com/drive/u/1/folders/1Nq56LLtr_DEE7CenwBxWMjfuZ0yElnnC)


-> **runs** : Contient les runs des différents entraînements YOLO et RTMDet, les runs sont disponibles ici : [runs](https://drive.google.com/drive/u/1/folders/1Nq56LLtr_DEE7CenwBxWMjfuZ0yElnnC)


-> **src** :

    -> inferences : Comprend le module d'inférence tel quel dans le code pour tester sur des images en utilisant les modèles pré-entraînés.

    -> kitti : Contient des premiers tests sur le dataset KITTI

    -> rtmaps_detection : Contient le diagramme du module d'inférence en temps réel, ainsin que ses scripts associés, afin de le faire fonctionner au sein de l'écosystème RTMaps

    -> rtmdet_configs : Contient les fichiers de configuration customisés pour les entraînements RTMDet

    -> scripts : Contient des scripts utiles aux différentes étapes, de la calibration de la caméra, à la génération du dataset annoté, en passant par de l'estimation de distance

    -> tests_unitaires : Contient les tests unitaires du code

    -> tools : Contient les logs des visualisations wandb, ainsi que les outils de visualisation réalisés par le biais de streamlit.

-> **train_*.py** : Scripts d'entraînements de tous les modèles.

---

# Étapes initiales

**Toutes les commandes doivent être exécutées à la racine du projet `A2RL_Stage`.**

**ETAPE 0 :** Lancer le "./clean.sh all" 

**ETAPE 1:** Lancer l'installation du poetry avec : "poetry lock" puis "poetry install"

**ETAPE 2:** Lancer les tests avec : "poetry run pytest src/tests_unitaires/"

**ETAPE 3:** Pour le script extract_and_synchronize_gt_image_pairs.py, utiliser Python3.10, sinon Python3.11. "poetry env use python3.x", et modifier dans le pyproject.toml : python = "^3.x"

---

# Documentation

Génerer la documentation avec "poetry run sphinx-build -b html -d _build/doctrees docs docs/_build/html -v"

---

# Module Entraînement

## Gestion des données et Annotation Automatique

Avant d'annoter, vous devez configurer le .env contenant les matrices K, D, R et t de la caméra. Elles sont actuellement définies en suivant la calibration donnée par :

- "poetry run python3 src/scripts/calibration.py"

La calibration a été réalisé avec une résolution de 1280x720, il faut donc adapter les valeurs selon la résolution.

**ETAPE 0 Génération de données** (facultative) : Pour regénérer les données à partir d'un rosbag (Python 3.10 nécessaire) :

- source /opt/ros/humble/setup.bash
- source ~/Documents/6a2rl-fr4iav/install/setup.bash
- Configurer quel rosbag extraire dans extract_and_synchronize_gt_image_pairs.py
- "poetry run python3 src/scripts/extract_and_synchronize_gt_image_pairs.py"

Les données sont générées dans /donnees.

**ETAPE 1 :** Les données utilisées actuellement viennent de /donnees. Le séparer en 3 parties (train test val) : 

- "poetry run python3 src/scripts/split_dataset.py" 

(à configurer pour choisir la proportion de chaque split, par défaut 70% train, 20% val et 10% test)

**ETAPE 2 :** Annoter un dataset avec "poetry run python3 src/scripts/creation_dataset_gt.py" basé sur le GT du simulateur Autonoma.

## Lancement des entraînements

**ETAPE 0: Centralisation** *(facultative)* : La centralisation des résultats est faite automatiquement, les résultats sont accessibles sur wandb. 

**ETAPE 1 :** Entraîner selon 2 méthodes différentes : 

- YOLO : 
    - Entraînements, validations, et prédictions via l'utilisation des modèles de YOLO par API 

    Pour la configuration :
    
    - "MODEL" ou "MODELS" sont les modèles choisis pour entraîner
    - "EPOCHS" est le nombre de fois que le modèle s'entraîne avec les données

    Pour le lancement des modèles YOLO : 

    - "poetry run python3 train_yolo.py" 
    - ou à distance : "nohup poetry run python3 train_yolo.py > train_yolo.log 2>&1 &"


- RTMDet : 
    - Entraînements, validations, et prédictions via l'utilisation des modèles de YOLO par API 

        Pour la configuration :

        - "MODEL" ou "MODELS" sont les modèles choisis pour entraîner
        - "EPOCHS" est le nombre de fois que le modèle s'entraîne avec les données

    Pour le lancement des modèles RTMDet : 

    - "conda env create -f openmmlab2_environment.yml" (compatible CUDA 11.8)
    - "conda activate openmmlab2"
    - "python train_rtmdet.py" 
    -  ou à distance : "nohup python train_rtmdet.py > train_rtmdet.log 2>&1 &"

Afin d'entraîner les réseaux de neurones qui entraînent la prédiction d'angle et de vitesse : 

- "python yaw_speed/train_yaw_speed_img_bbox.py" 
- ou à distance : "nohup python yaw_speed/train_yaw_speed_img_bbox.py > train_yaw_speed_img_bbox.log 2>&1 &"

---

# Module Inférence

**ETAPE 1:**  Pour utiliser les fonctionnalités dans une interface web : lancer l'application Streamlit avec : 

- "./src/tools/app_streamlit/run_streamlit.sh"

- Visualiser ici : http://localhost:8502

Afin de garantir le bon fonctionnement de ce projet sur la majorité des machines, l'inférence des modèles rtmdet n'est pas disponible dans streamlit.

**ETAPE 1 bis:**  Il est cependant possible de générer les inférences rtmdet à partir du code : 

- "conda env create -f openmmlab2_environment.yml" (compatible CUDA 11.8) (disponible aussi sur la machine aladin01)

- "conda activate openmmlab2"

- "git clone git@github.com:open-mmlab/mmdetection.git"

- Configurer le fichier src/inferences/generic_inferences_YSD.py avec : pour YOLO : poids uniquement, pour RTMDet : poids et config (voir exemples dans le code), ainsi que les poids du modèle de prédiction angle, vitesse et distance.

- "python -m src.inferences.generic_inferences_YSD" pour lancer des modèles rtmdet ou yolo

Si problème d'environnement CUDA, il est possible de lancer les modèles YOLO uniquement :

- "poetry run python3 src/inferences/generic_inferences_YSD.py"

- Visualiser les inférences dans src/inferences/output

---

# Module RTMaps

**ETAPE 0 : Configuration** 
- Installation de ROS2 humble : https://docs.ros.org/en/humble/Installation.html

- Sources des environnements :
    - "source /opt/ros/humble/setup.bash"
    - "source ~/Documents/6a2rl-fr4iav/install/setup.bash"

- Si le chemins sont mal configurés : 
    - "export LD_LIBRARY_PATH=/opt/ros/humble/lib:/opt/ros/humble/lib/x86_64-linux-gnu:/opt/rtmaps/lib:/usr/local/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
    - "export PYTHONPATH=~/Documents/6a2rl-fr4iav/install/lib/python3.10/site-packages:$PYTHONPATH"

**ETAPE 1 :** "rtmaps" dans le terminal sourcé

**ETAPE 2 : Lancement de la simulation**

- rtmaps_detection contient un diagramme detection_yaw_speed_distance.rtd à ouvrir dans RTMaps
- Configurer le composant Python Bridge avec obligatoirement : le fichier de poids pré-entrainé de détection, le fichier de poids pré-entraîné du réseau angle-vitesse-distance, afficher les boxes ou non, afficher les informations complémentaires ou non.
- Configurer la source de données (caméra, ou ROS2 subscriber pour lire un rosbag)
- Lancer l'éxécution


