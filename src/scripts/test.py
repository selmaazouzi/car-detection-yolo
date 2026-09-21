import os
import cv2

# ----------------------------
# ⚙️ Paramètres à modifier
# ----------------------------
IMAGE_PATH = "new_labels/images/image_9451.png"
LABEL_PATH = "new_labels/labels/image_9451.txt"
OUTPUT_PATH = "new_labels/debug_yolo_view.jpg"

# ----------------------------
# 🧩 Fonction d'affichage YOLO
# ----------------------------
def visualize_yolo_label(image_path, label_path, output_path):
    # Charger image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image non trouvée : {image_path}")
    h, w = img.shape[:2]

    # Charger le label YOLO
    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, x, y, bw, bh = map(float, parts)

        # Convertir coordonnées normalisées → pixels
        xc, yc, ww, hh = x * w, y * h, bw * w, bh * h
        x1, y1 = int(xc - ww / 2), int(yc - hh / 2)
        x2, y2 = int(xc + ww / 2), int(yc + hh / 2)

        # Dessiner rectangle et classe
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"class {int(cls)}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Sauvegarde
    cv2.imwrite(output_path, img)
    print(f"✅ Image sauvegardée : {output_path}")

# ----------------------------
# 🚀 Lancer le test
# ----------------------------
if __name__ == "__main__":
    visualize_yolo_label(IMAGE_PATH, LABEL_PATH, OUTPUT_PATH)
