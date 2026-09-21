import rtmaps.types
from rtmaps.base_component import BaseComponent
import rtmaps.core as rt
import numpy as np
import random
from ultralytics import YOLO
try:
    # Cas où le projet est vu comme package (Sphinx / Poetry)
    from src.scripts.kalman_tracking import (
        TrackKalman)
# --- utilitaire couleur ---
def RGBTo32bitInt(r, g, b):
    return int('%02x%02x%02x' % (int(r), int(g), int(b)), 16)

# --- RTMaps component ---
class rtmaps_python(BaseComponent):
    def __init__(self):
        BaseComponent.__init__(self)

    def Dynamic(self):
        self.add_property("model", "YOLO .pt", rtmaps.types.FILE)
        self.add_property("confidence", 0.6)
        self.add_property("useGPU", True)
        self.add_property("display_boxes", True)
        self.add_property("display_predicted_trajectory", True)
        self.add_property("future_steps", 10)

        self.add_input("in", rtmaps.types.IPL_IMAGE)
        self.add_output("nb_vehicles", rtmaps.types.AUTO)
        self.add_output("detected_boxes", rtmaps.types.DRAWING_OBJECT, buffer_size=50)

    def Birth(self):
        useGPU = self.properties["useGPU"].data
        self.device = 'cpu'
        if useGPU:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.set_device(0)
                    self.device = 0
            except Exception:
                self.device = 'cpu'

        # load YOLO detection+tracking model
        self.weight = self.properties["model"].data
        self.confidence = float(self.properties["confidence"].data)
        self.model = YOLO(self.weight)

        # colors for classes (may be 1 class)
        self.class_colors = {}
        self.default_colors = [[random.randint(0,255) for _ in range(3)] for _ in range(20)]

        # trackers dict keyed by track_id
        self.trackers = {}
        self.frame_idx = 0

        # display options
        self.display_boxes = bool(self.properties["display_boxes"].data)
        self.display_predicted_trajectory = bool(self.properties["display_predicted_trajectory"].data)
        self.future_steps = int(self.properties["future_steps"].data)

    def Core(self):
        # read input image
        img = self.inputs["in"].ioelt.data.image_data
        if img is None:
            return

        self.frame_idx += 1
        h, w = img.shape[:2]

        # run tracker (Ultralytics track)
        # use persist=True so track IDs are stable across frames
        results = self.model.track(np.array(img), persist=True, conf=self.confidence, device=self.device, stream=False)

        # results may be a list; take first element (frame)
        if isinstance(results, (list, tuple)):
            result = results[0]
        else:
            result = results

        detected_boxes = rtmaps.types.Ioelt()
        detected_boxes.data = []
        i = 0
        nb_vehicles = 0

        # First, predict step for all existing trackers (advance one frame)
        for tr in self.trackers.values():
            tr.predict()

        # Process each detection + track id
        for box in result.boxes:
            # box.xyxy is a tensor-like, box.id may be present when using track()
            try:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            except Exception:
                # fallback if structure differs
                coords = np.array(box.xyxy).flatten().astype(int)
                x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]

            # clamp
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)

            # track id (if not present, fallback to -1)
            try:
                track_id = int(box.id[0].item())
            except Exception:
                # some versions may have box.id as tensor shape (), or missing
                try:
                    track_id = int(box.id.item())
                except Exception:
                    track_id = -1

            # count vehicles for class 0 or all boxes
            try:
                cls = int(box.cls[0].item())
            except Exception:
                cls = 0
            if cls == 0:
                nb_vehicles += 1

            # ensure color for class
            if cls not in self.class_colors:
                self.class_colors[cls] = self.default_colors[cls % len(self.default_colors)]
            r_c, g_c, b_c = self.class_colors[cls]

            # update/create tracker using track_id
            if track_id in self.trackers:
                self.trackers[track_id].update((x1, y1, x2, y2), frame_idx=self.frame_idx)
            else:
                self.trackers[track_id] = TrackKalman(track_id, (x1, y1, x2, y2))
                self.trackers[track_id].last_update_frame = self.frame_idx

            # DRAW bbox rectangle
            if self.display_boxes:
                detected_boxes.data.append(rtmaps.types.DrawingObject())
                detected_boxes.data[i].kind = 2  # rectangle
                detected_boxes.data[i].color = RGBTo32bitInt(r_c, g_c, b_c)
                detected_boxes.data[i].width = 2
                rect = rtmaps.types.Rectangle()
                rect.x1, rect.y1, rect.x2, rect.y2 = x1, y1, x2, y2
                detected_boxes.data[i].data = rect
                i += 1

                # draw ID text
                detected_boxes.data.append(rtmaps.types.DrawingObject())
                detected_boxes.data[i].kind = 3  # text
                txt = rtmaps.types.Text()
                txt.text = f"ID:{track_id}"
                detected_boxes.data[i].data = txt
                detected_boxes.data[i].color = RGBTo32bitInt(r_c, g_c, b_c)
                i += 1

            # optionally draw predicted future (as lines)
            if self.display_predicted_trajectory:
                trk = self.trackers[track_id]
                future_pts = trk.predict_future(n_frames=self.future_steps)
                if len(future_pts) >= 2:
                    # create polyline as sequence of lines
                    for j in range(1, len(future_pts)):
                        p1 = future_pts[j-1]
                        p2 = future_pts[j]
                        detected_boxes.data.append(rtmaps.types.DrawingObject())
                        detected_boxes.data[i].kind = 1  # line
                        detected_boxes.data[i].color = RGBTo32bitInt(r_c, g_c, b_c)
                        detected_boxes.data[i].width = 2
                        line = rtmaps.types.Line()
                        # convert to ints
                        line.x1, line.y1 = int(round(p1[0])), int(round(p1[1]))
                        line.x2, line.y2 = int(round(p2[0])), int(round(p2[1]))
                        detected_boxes.data[i].data = line
                        i += 1

        # Optional: remove trackers that have not been updated for a long time
        # Here we remove trackers not updated for > 50 frames (tunable)
        to_del = []
        max_age = 50
        for tid, trk in self.trackers.items():
            if (self.frame_idx - trk.last_update_frame) > max_age:
                to_del.append(tid)
        for tid in to_del:
            del self.trackers[tid]

        # write outputs
        self.write("detected_boxes", detected_boxes)
        self.write("nb_vehicles", nb_vehicles)

    def Death(self):
        pass
