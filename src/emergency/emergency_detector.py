"""Optional emergency-class detector; standard COCO vehicle classes are not enough."""
from pathlib import Path


class EmergencyDetector:
    def __init__(self, model_path=None, class_names=None, confidence=.4):
        self.model = None
        self.class_names = class_names or []
        self.confidence = float(confidence)
        if model_path:
            if not Path(model_path).is_file(): raise FileNotFoundError(f"Emergency model not found: {model_path}")
            from ultralytics import YOLO
            self.model = YOLO(str(model_path))

    @property
    def active(self): return self.model is not None

    def detect_frame(self, frame, lane_mapper):
        if not self.model: return []
        events = []
        for result in self.model.predict(frame, conf=self.confidence, verbose=False):
            for box in result.boxes:
                name = result.names[int(box.cls[0].item())]
                if self.class_names and name not in self.class_names: continue
                bounds = box.xyxy[0].cpu().tolist()
                lane, _ = lane_mapper.assign_vehicle_to_lane(bounds, frame.shape)
                events.append({"vehicle_type": name, "lane_id": lane, "confidence": float(box.conf[0].item())})
        return events

    def detect_emergency_vehicles(self, detections):
        """Compatibility method: only explicitly identified emergency labels pass."""
        return [d for d in detections if d.get("is_emergency") is True]

    @staticmethod
    def override_signal(emergency_events):
        return (True, emergency_events[0].get("lane_id")) if emergency_events else (False, None)
