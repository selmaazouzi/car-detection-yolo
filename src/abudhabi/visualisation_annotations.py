import os
import cv2
import re
import shutil
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# === CONFIGURATION ===
DATASET = "kinetiz"
ONLY_DETECTIONS = True  

DATASET_DIR = f"overlays_{DATASET}_v1/images"
LABELS_DIR = f"overlays_{DATASET}_v1/labels"
OUTPUT_DIR = f"overlays_{DATASET}_v1"
A_VERIFIER_DIR = os.path.join(OUTPUT_DIR, "a_verifier")

os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)
os.makedirs(A_VERIFIER_DIR, exist_ok=True)

# === UTILITAIRES ===
def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(s))]

def list_images(image_dir, labels_dir, only_detections=True):
    image_files = [f for f in os.listdir(image_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    label_files = {os.path.splitext(f)[0] for f in os.listdir(labels_dir)
                   if f.lower().endswith('.txt')}

    if only_detections:
        filtered = [os.path.join(image_dir, f)
                    for f in image_files if os.path.splitext(f)[0] in label_files]
    else:
        filtered = [os.path.join(image_dir, f) for f in image_files]

    return sorted(filtered, key=natural_key)

def load_existing_label(path, w, h):
    """
    Charge un label YOLO (format : class xc yc w h [conf]) 
    et renvoie (x1, y1, x2, y2, conf)
    """
    if not os.path.exists(path):
        return None

    try:
        with open(path, 'r') as f:
            lines = f.readlines()
            boxes = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, xc, yc, bw, bh = map(float, parts[:5])
                conf = float(parts[5]) if len(parts) >= 6 else None

                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h

                boxes.append((x1, y1, x2, y2, conf))
            return boxes if boxes else None
    except Exception as e:
        print(f"[WARN] Erreur lecture label {path}: {e}")
        return None

def delete_overlay_image(image_path):
    overlay_img_path = os.path.join(OUTPUT_DIR, "images", os.path.basename(image_path))
    if os.path.exists(overlay_img_path):
        os.remove(overlay_img_path)
        print(f"[INFO] Image overlay supprimée : {os.path.basename(overlay_img_path)}")

# === INITIALISATION ===
images = list_images(DATASET_DIR, LABELS_DIR, only_detections=ONLY_DETECTIONS)
if not images:
    raise ValueError("Aucune image trouvée selon le mode choisi (only_detections).")

idx = 0
patches = []

fig, ax = plt.subplots(figsize=(10, 6))
plt.subplots_adjust(bottom=0.25)

img_bgr = cv2.imread(images[idx])
im_artist = ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
ax.axis('off')

ax_slider = fig.add_axes([0.1, 0.1, 0.8, 0.03])
slider = Slider(ax_slider, "Frame", 0, len(images) - 1, valinit=0, valstep=1)

# --- Fonctions ---
def draw_image(i):
    global patches
    if i < 0 or i >= len(images):
        return

    for p in patches:
        p.remove()
    patches.clear()

    path = images[i]
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    im_artist.set_data(img_rgb)
    ax.set_title(os.path.basename(path))

    h, w = img_bgr.shape[:2]
    label_path = os.path.join(LABELS_DIR, os.path.splitext(os.path.basename(path))[0] + ".txt")
    boxes = load_existing_label(label_path, w, h)
    if boxes:
        for (x1, y1, x2, y2, conf) in boxes:
            rect = ax.add_patch(
                plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor='green', linewidth=2)
            )
            patches.append(rect)

    fig.canvas.draw_idle()

# --- Événements ---
def on_slider(val):
    global idx
    idx = int(val)
    draw_image(idx)

def on_key(event):
    global idx, images
    if idx >= len(images):
        return

    path = images[idx]

    if event.key == "right":
        idx = min(len(images) - 1, idx + 1)
        slider.set_val(idx)
        draw_image(idx)

    elif event.key == "left":
        idx = max(0, idx - 1)
        slider.set_val(idx)
        draw_image(idx)

    elif event.key == " ":
        label_path = os.path.join(LABELS_DIR, os.path.splitext(os.path.basename(path))[0] + ".txt")

        if os.path.exists(label_path):
            os.remove(label_path)
            print(f"[INFO] Label supprimé : {os.path.basename(label_path)}")

        delete_overlay_image(path)

        dst_path = os.path.join(A_VERIFIER_DIR, os.path.basename(path))
        shutil.copy(path, dst_path)
        print(f"[INFO] Image copiée vers a_verifier : {os.path.basename(path)}")

        images.pop(idx)
        if len(images) == 0:
            print("[INFO] Plus d’images à afficher.")
            plt.close(fig)
            return

        idx = min(idx, len(images) - 1)
        slider.valmax = len(images) - 1
        slider.set_val(idx)
        draw_image(idx)

    elif event.key in ("escape", "q"):
        plt.close(fig)

# --- Brancher événements ---
slider.on_changed(on_slider)
fig.canvas.mpl_connect("key_press_event", on_key)

draw_image(idx)
plt.show()
