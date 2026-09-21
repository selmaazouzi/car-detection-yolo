import cv2
import numpy as np
from pathlib import Path
from filterpy.kalman import KalmanFilter
import argparse
import matplotlib.pyplot as plt

# Tracker simple sur centroides avec prédiction future
class TrackKalman:
    def __init__(self, track_id, bbox):
        self.id = track_id
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2

        self.kf = KalmanFilter(dim_x=2, dim_z=2)
        self.kf.x = np.array([cx, cy], dtype=float)
        self.kf.F = np.eye(2)  # Pas de dynamique dans l'état
        self.kf.H = np.eye(2)
        self.kf.P *= 1000.
        self.kf.R = np.eye(2) * 10
        self.kf.Q = np.eye(2)

        self.trace = [(cx, cy)]
        self.prev_pos = np.array([cx, cy], dtype=float)
        self.v = np.array([0.0, 0.0])  # vitesse estimée à partir des différences

    def predict(self):
        self.kf.predict()

    def update(self, bbox):
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        current_pos = np.array([cx, cy], dtype=float)

        # Estimation de la vitesse comme différence entre positions
        self.v = current_pos - self.prev_pos
        self.prev_pos = current_pos.copy()

        self.kf.update(current_pos)
        self.trace.append((self.kf.x[0], self.kf.x[1]))

    def get_state(self):
        return self.kf.x

    def predict_future(self, n_frames=10):
        # Prédit n_frames positions futures en utilisant la vitesse estimée
        future_positions = []
        x_pred, y_pred = self.kf.x
        for _ in range(n_frames):
            x_pred += self.v[0]
            y_pred += self.v[1]
            future_positions.append((x_pred, y_pred))
        return future_positions

def yolo_to_xyxy(x, y, w, h, img_w, img_h):
    xmin = int((x - w / 2) * img_w)
    ymin = int((y - h / 2) * img_h)
    xmax = int((x + w / 2) * img_w)
    ymax = int((y + h / 2) * img_h)
    return xmin, ymin, xmax, ymax

def main(args):
    labels_dir = Path(args.labels_dir)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    label_files = sorted(labels_dir.glob("*.txt"))
    images = sorted([f for ext in ["*.jpeg","*.jpg","*.png","*.JPEG","*.JPG","*.PNG"] 
                     for f in images_dir.glob(ext)])

    trackers = {}  # dict avec track_id comme clé

    for label_path in label_files:
        filename = label_path.stem
        img_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            p = images_dir / (filename + ext)
            if p.exists():
                img_path = p
                break
        if img_path is None:
            print(f"[WARN] Image manquante pour {filename}")
            continue

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        with open(label_path, "r") as f:
            lines = f.read().strip().split("\n")

        # Prédiction des trackers existants
        for trk in trackers.values():
            trk.predict()

        # Mise à jour avec les nouvelles détections
        for line in lines:
            if not line.strip():
                continue
            parts = line.split()
            x, y, bw, bh = map(float, parts[1:5])
            track_id = int(parts[6])
            bbox = yolo_to_xyxy(x, y, bw, bh, w, h)

            if track_id in trackers:
                trackers[track_id].update(bbox)
            else:
                trackers[track_id] = TrackKalman(track_id, bbox)

        # Dessin sur l’image
        for trk in trackers.values():
            x_c, y_c = trk.get_state()
            cv2.circle(img, (int(x_c), int(y_c)), 10, (0, 0, 255), 2)
            cv2.putText(img, f"ID {trk.id}", (int(x_c) - 10, int(y_c) - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            # Trajectoire future
            future = trk.predict_future(n_frames=10)
            for i in range(1, len(future)):
                pt1 = (int(future[i-1][0]), int(future[i-1][1]))
                pt2 = (int(future[i][0]), int(future[i][1]))
                cv2.line(img, pt1, pt2, (255, 0, 0), 2)  # bleu pour futur

        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), img)
        print(f"Image sauvegardée: {out_path}")

        if args.plot:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.imshow(img_rgb)
            plt.title(f"Frame: {filename}")
            plt.axis('off')
            plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kalman tracking centroides YOLO avec prédiction future")
    parser.add_argument("--labels_dir", type=str, required=True)
    parser.add_argument("--images_dir", type=str, required=True)
    parser.add_argument("--img_width", type=int, default=1280)
    parser.add_argument("--img_height", type=int, default=720)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    main(args)
