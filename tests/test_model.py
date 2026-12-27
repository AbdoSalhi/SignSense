import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("torchvision"),"torchvision unavailable: installation blocked by DNS")
class PreprocessingTests(unittest.TestCase):
    def test_saved_preprocessing_roundtrip_and_rgb(self):
        import torch
        import numpy as np
        import cv2
        from PIL import Image
        from signsense.model import build_classifier,load_classifier,transform,PREPROCESS
        model=build_classifier()  # random weights ONLY for serialization/preprocessing mechanics
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"test.pt"
            torch.save({"state_dict":model.state_dict(),"class_ids":list(range(43)),"architecture":"mobilenet_v3_small","preprocess":PREPROCESS},path)
            loaded,tf,metadata=load_classifier(path,torch.device("cpu"))
            bgr=np.zeros((31,25,3),np.uint8); bgr[:,:,2]=255
            image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            tensor=tf(image)
            self.assertTrue(torch.equal(tensor,transform()(image)))
            self.assertEqual(tuple(tensor.shape),(3,96,96))
            self.assertAlmostEqual(tensor[0,0,0].item(),(1-.485)/.229,places=4)
            self.assertFalse(loaded.training)


if __name__=="__main__": unittest.main()
