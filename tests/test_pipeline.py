"""Injected deterministic test doubles are NOT learned recognition models."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from signsense.common import load_config
from signsense.pipeline import Pipeline,check_models
from signsense.media import video_writer


class PipelineTests(unittest.TestCase):
    def setUp(self): self.config=load_config()

    def pipeline(self,detections,probs=None):
        def classifier(crops):
            return [probs or [1. if k==14 else 0. for k in range(43)] for crop in crops]
        return Pipeline(self.config,detector=lambda frame:detections,classifier=classifier)

    def test_missing_models_actionable_no_download(self):
        self.config["detector"]="missing_detector.pt"; self.config["classifier"]="missing_classifier.pt"
        with self.assertRaisesRegex(FileNotFoundError,"signsense.train"):
            Pipeline(self.config)

    def test_empty_detections(self):
        frame=np.zeros((60,80,3),dtype=np.uint8)
        rendered,observations,stats=self.pipeline([]).process(frame)
        self.assertFalse(observations); self.assertEqual(rendered.shape,frame.shape)
        self.assertGreater(stats["pipeline_ms"],0)

    def test_invalid_crops_discarded_and_safe_valid_crop(self):
        pipeline=self.pipeline([((4,4,4,12),.9),((-2,-3,20,20),.8),((100,100,120,120),.9)])
        _,obs,_=pipeline.process(np.zeros((50,50,3),np.uint8))
        self.assertEqual(len(obs),1); self.assertEqual(obs[0]["box"],(0,0,20,20))
        self.assertEqual(obs[0]["class_id"],14); self.assertEqual(obs[0]["detector_confidence"],.8)

    def test_uncertain_and_margin(self):
        probs=[0.]*43; probs[14]=.5; probs[17]=.5
        _,obs,_=self.pipeline([((0,0,20,20),.9)],probs).process(np.zeros((30,30,3),np.uint8))
        self.assertIsNone(obs[0]["class_id"]); self.assertFalse(obs[0]["accepted"])

    def test_bad_frame(self):
        with self.assertRaises(ValueError): self.pipeline([]).process(None)

    def test_video_roundtrip_resources_and_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"mechanics.mp4"
            writer=video_writer(path,12.,64,48)
            try:
                for i in range(7): writer.write(np.full((48,64,3),i*20,np.uint8))
            finally: writer.release()
            cap=cv2.VideoCapture(str(path)); count=0
            try:
                self.assertTrue(cap.isOpened()); self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),12.,places=1)
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    _,obs,_=self.pipeline([]).process(frame)
                    self.assertEqual(frame.shape,(48,64,3)); count+=1
            finally: cap.release()
            self.assertFalse(cap.isOpened()); self.assertEqual(count,7)

    def test_camera_release_and_disconnect(self):
        from signsense.media import LatestCamera
        class Capture:
            def __init__(self,*a): self.released=False
            def isOpened(self): return True
            def set(self,*a): pass
            def read(self): return False,None
            def release(self): self.released=True
        capture=Capture()
        with patch("signsense.media.cv2.VideoCapture",return_value=capture):
            camera=LatestCamera(99)
            try:
                with self.assertRaisesRegex(RuntimeError,"disconnected"): camera.read()
            finally: camera.release()
            self.assertTrue(capture.released); self.assertFalse(camera.thread.is_alive())


if __name__=="__main__": unittest.main()
