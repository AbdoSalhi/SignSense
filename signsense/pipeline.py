"""Actual two-stage inference. Missing models never trigger automatic downloads."""
import time
from pathlib import Path
import cv2
import numpy as np
from .common import clip_box, descriptions
from .tracking import Tracker


def check_models(config):
    missing=[config[k] for k in ("detector","classifier") if not Path(config[k]).is_file()]
    if missing:
        raise FileNotFoundError("Trained models missing: " + ", ".join(missing) +
            ". Run python -m signsense.data download, prepare, then python -m signsense.train classifier and detector. See README.md.")


class Pipeline:
    def __init__(self, config, detector=None, classifier=None):
        self.config=config.copy(); self.catalog=descriptions()
        if detector is None or classifier is None:
            check_models(config)
            from ultralytics import YOLO
            from .model import load_classifier,device_for,yolo_device
            self.device=device_for(config["device"])
            self.yolo_device=yolo_device(self.device)
            self.detector=YOLO(config["detector"])
            if dict(self.detector.names) != {0:"traffic_sign"}:
                raise ValueError("Detector must be fine-tuned single-class traffic_sign; COCO weights are not supported")
            self.classifier,self.transform,self.metadata=load_classifier(config["classifier"],self.device)
            self.injected=False
        else:
            # Injection is reserved for mechanical unit tests, never application predictions.
            self.detector,self.classifier=detector,classifier; self.injected=True
        self.reset()

    def reset(self):
        c=self.config
        self.tracker=Tracker(c["smoothing"],c["track_iou"],c["track_max_age"])

    def sync(self):
        if not self.injected and self.device.type=="cuda":
            import torch
            torch.cuda.synchronize(self.device)

    def process(self, frame, track=True):
        if frame is None or frame.ndim!=3 or frame.shape[2]!=3 or not frame.size:
            raise ValueError("Expected nonempty BGR image")
        self.sync(); began=time.perf_counter()
        cfg=self.config
        if self.injected:
            detected=self.detector(frame)
        else:
            pred=self.detector.predict(frame,conf=cfg["detector_threshold"],imgsz=cfg["detector_size"],device=self.yolo_device,verbose=False)[0]
            detected=[(b,c) for b,c in zip(pred.boxes.xyxy.cpu().tolist(),pred.boxes.conf.cpu().tolist())]
        observations,crops=[],[]
        h,w=frame.shape[:2]
        for box,confidence in detected:
            clipped=clip_box(box,w,h)
            if clipped is None or confidence<cfg["detector_threshold"]: continue
            x1,y1,x2,y2=clipped
            crops.append(frame[y1:y2,x1:x2])
            observations.append({"box":clipped,"detector_confidence":float(confidence)})
        if crops:
            if self.injected:
                probabilities=self.classifier(crops)
            else:
                import torch
                from PIL import Image
                batch=torch.stack([self.transform(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))) for crop in crops]).to(self.device)
                with torch.inference_mode():
                    probabilities=self.classifier(batch).softmax(1).cpu().tolist()
            for obs,probs in zip(observations,probabilities):
                obs["probabilities"]=list(probs)
        if track: observations=self.tracker.update(observations)
        for j,obs in enumerate(observations):
            probs=obs.pop("probabilities")
            ranking=np.argsort(probs)[::-1]
            cls=int(ranking[0]); confidence=float(probs[cls]); margin=confidence-float(probs[ranking[1]])
            accepted=confidence>=cfg["classifier_threshold"] and margin>=cfg["margin_threshold"]
            obs.update({"class_id":cls if accepted else None,"candidate_id":cls,"classifier_confidence":confidence,"margin":margin,
                        "track_id":obs.get("track_id",j+1),"accepted":bool(accepted)})
        rendered=self.render(frame,observations)
        self.sync(); elapsed=time.perf_counter()-began
        return rendered,observations,{"pipeline_ms":elapsed*1000,"pipeline_fps":1/elapsed if elapsed else 0.}

    def render(self,frame,observations):
        out=frame.copy()
        for obs in observations:
            x1,y1,x2,y2=obs["box"]
            color=(122,218,70) if obs["accepted"] else (0,190,250)
            # OpenCV's built-in font is ASCII; the GUI detail panel supports French fully.
            label=self.catalog[obs["class_id"]]["name_en"] if obs["accepted"] else "Uncertain"
            text=f"#{obs['track_id']} {label} | D {obs['detector_confidence']:.2f} C {obs['classifier_confidence']:.2f}"
            cv2.rectangle(out,(x1,y1),(x2-1,y2-1),color,2)
            cv2.putText(out,text,(max(0,x1),max(18,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
        return out
