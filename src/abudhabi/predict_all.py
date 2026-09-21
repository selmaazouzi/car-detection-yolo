import os
import cv2
import numpy as np
from ultralytics import YOLO

# === PARAMÈTRES ===
DATASET = "kinetiz"
DATASET_DIR = f"/home/tarik/Documents/CAMERARecording/RTMapsProjectFiles/v2/Diagrams/images_{DATASET}_high"
OUTPUT_DIR = f"overlays_{DATASET}_v1"
MODEL_PATH = "train/600/12/yolo12s/train/weights/best.pt"
CLASS_ID = 0
CONF_THRES = 0.6

# === UTILITAIRES ===
def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    x_c = (x1 + x2) / 2 / img_w
    y_c = (y1 + y2) / 2 / img_h
    w = abs(x2 - x1) / img_w
    h = abs(y2 - y1) / img_h
    return x_c, y_c, w, h

def list_images(folder):
    return sorted(
        [os.path.join(folder, f) for f in os.listdir(folder)
         if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    )

# === MAIN ===
def main():
    if not os.path.exists(DATASET_DIR):
        print(f"[ERREUR] Dossier introuvable : {DATASET_DIR}")
        return

    os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "labels"), exist_ok=True)

    print("[INFO] Chargement du modèle YOLO...")
    model = YOLO(MODEL_PATH)

    images = list_images(DATASET_DIR)
    print(f"[INFO] {len(images)} images trouvées.")

    for idx, img_path in enumerate(images, 1):
        base = os.path.splitext(os.path.basename(img_path))[0]
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[!] Impossible de lire {img_path}")
            continue
        h, w = img_bgr.shape[:2]

        # === Prédiction YOLO
        results = model.predict(source=img_path, conf=CONF_THRES, save=False, stream=True)
        result = next(iter(results))
        boxes = result.boxes

        label_path = os.path.join(OUTPUT_DIR, "labels", f"{base}.txt")

        if len(boxes) == 0:
            # 🔸 Pas de détection → label vide
            open(label_path, "w").close()
            annotated = img_bgr.copy()
            cv2.putText(annotated, "No detection", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            print(f"[{idx}/{len(images)}] {base} : aucune détection")
        else:
            # 🔹 On prend la bbox la plus confiante
            best_box = boxes[boxes.conf.argmax()]
            x1, y1, x2, y2 = map(int, best_box.xyxy[0].tolist())
            conf = float(best_box.conf[0])

            # Sauvegarde label YOLO avec conf
            x_c, y_c, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)
            with open(label_path, "w") as f:
                f.write(f"{CLASS_ID} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f} {conf:.4f}\n")

            # Annoter image
            annotated = img_bgr.copy()
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            print(f"[{idx}/{len(images)}] {base} traité (conf={conf:.2f})")

        # === Sauvegarde image annotée (toujours)
        out_img_path = os.path.join(OUTPUT_DIR, "images", os.path.basename(img_path))
        cv2.imwrite(out_img_path, annotated)

    print("\n[FIN] Toutes les images ont été traitées.")

if __name__ == "__main__":
    main()
