import cv2
import numpy as np
from ultralytics import YOLO
from typing import Dict, List, Optional


class PlateDetector:
    def __init__(
        self,
        weights: str = 'runs/detect/lp_ultra_fast/weights/best.pt',
        device: str = 'cpu',
        image_size: int = 640,
        conf: float = 0.35,
        iou: float = 0.45,
    ):
        self.weights = weights
        self.device = device
        self.image_size = image_size
        self.conf_thres = conf
        self.iou_thres = iou
        self.weight_paths = [item.strip() for item in str(self.weights).split(',') if item.strip()]
        self.models = []
        print(f"Loading YOLO model from {self.weights}")
        try:
            for weight_path in self.weight_paths:
                self.models.append(YOLO(weight_path))
            self.model = self.models[0] if self.models else None
            print(f"Model loaded successfully ({len(self.models)} weight file(s))")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            self.models = []
        self.class_names = self.model.names if self.model is not None else {}
        self.plate_class_ids = [0]

    def detect(self, frame: np.ndarray) -> List[Dict[str, Optional[float]]]:
        if self.model is None:
            return []
        
        if frame is None or frame.size == 0:
            return []

        detections = []
        for model_index, model in enumerate(self.models, start=1):
            results = model(
                frame,
                imgsz=self.image_size,
                conf=self.conf_thres,
                iou=self.iou_thres,
                device=self.device,
            )

            if len(results) == 0:
                continue

            model_name = self.weight_paths[model_index - 1] if model_index - 1 < len(self.weight_paths) else model_index
            print(f"YOLO model {model_index}/{len(self.models)} ({model_name}) detections: {len(results[0].boxes)} boxes")

            for box in results[0].boxes:
                try:
                    class_id = int(box.cls.cpu().numpy()[0])
                except Exception:
                    class_id = int(box.cls)

                if self.plate_class_ids and class_id not in self.plate_class_ids:
                    continue

                try:
                    confidence = float(box.conf.cpu().numpy()[0])
                except Exception:
                    confidence = float(box.conf)

                try:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
                except Exception:
                    coords = list(map(int, box.xyxy[0].tolist()))
                    x1, y1, x2, y2 = coords

                detections.append(
                    {
                        'x1': max(0, x1),
                        'y1': max(0, y1),
                        'x2': max(0, x2),
                        'y2': max(0, y2),
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': model.names.get(class_id, str(class_id)),
                    }
                )

        return self._deduplicate(detections)

    def _deduplicate(self, detections: List[Dict[str, Optional[float]]]) -> List[Dict[str, Optional[float]]]:
        detections.sort(key=lambda item: item['confidence'], reverse=True)
        kept = []
        for detection in detections:
            if all(self._iou(detection, previous) < self.iou_thres for previous in kept):
                kept.append(detection)
        return kept

    @staticmethod
    def _iou(first, second) -> float:
        x1 = max(first['x1'], second['x1'])
        y1 = max(first['y1'], second['y1'])
        x2 = min(first['x2'], second['x2'])
        y2 = min(first['y2'], second['y2'])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        if intersection == 0:
            return 0.0

        first_area = max(0, first['x2'] - first['x1']) * max(0, first['y2'] - first['y1'])
        second_area = max(0, second['x2'] - second['x1']) * max(0, second['y2'] - second['y1'])
        return intersection / max(1, first_area + second_area - intersection)


def draw_detection(frame: np.ndarray, detection: Dict[str, float], label: str) -> None:
    x1, y1, x2, y2 = detection['x1'], detection['y1'], detection['x2'], detection['y2']
    color = (15, 118, 110)
    thickness = 2

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    label_text = label or f"{detection['class_name']} {detection['confidence']:.2f}"
    text_size, baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    text_w, text_h = text_size
    box_y1 = max(0, y1 - text_h - baseline - 8)

    cv2.rectangle(
        frame,
        (x1, box_y1),
        (x1 + text_w + 12, box_y1 + text_h + baseline + 6),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        label_text,
        (x1 + 6, box_y1 + text_h + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        lineType=cv2.LINE_AA,
    )
