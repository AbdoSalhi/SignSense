"""Synthetic fixtures test mechanics only, never recognition accuracy."""
import math
import tempfile
import unittest
from pathlib import Path
from signsense.common import yolo_box,from_yolo,clip_box,iou,load_config,descriptions
from signsense.data import split_tracks,scene_partition
from signsense.tracking import Tracker
from signsense.evaluate import match_boxes


class GeometryTests(unittest.TestCase):
    def test_yolo_inclusive_full_frame(self):
        self.assertEqual(yolo_box((0,0,1359,799),1360,800),(.5,.5,1.,1.))

    def test_single_pixel_and_round_trip(self):
        for box in [(10,20,10,20),(100,50,139,89),(0,0,99,79)]:
            got=from_yolo(yolo_box(box,1000,800),1000,800)
            for a,b in zip(got,(box[0],box[1],box[2]+1,box[3]+1)): self.assertAlmostEqual(a,b)

    def test_invalid_annotations_fail_loudly(self):
        for box in [(-1,0,20,20),(10,10,9,20),(0,0,100,100)]:
            with self.assertRaises(ValueError): yolo_box(box,100,100)

    def test_crop_clipping(self):
        self.assertEqual(clip_box((-20,2,200,90),100,80),(0,2,100,80))
        for box in [(5,5,5,10),(100,0,110,10),(0,0,math.nan,3)]:
            self.assertIsNone(clip_box(box,100,100))

    def test_iou(self):
        self.assertEqual(iou((0,0,10,10),(0,0,10,10)),1)
        self.assertEqual(iou((0,0,10,10),(11,11,12,12)),0)


class DataTests(unittest.TestCase):
    def test_official_id_mapping(self):
        rows=descriptions(); self.assertEqual(len(rows),43)
        for i,name in [(0,"Speed limit 20 km/h"),(6,"End of speed limit 80 km/h"),(14,"Stop"),(17,"No entry"),(33,"Turn right ahead"),(34,"Turn left ahead"),(38,"Keep right"),(39,"Keep left"),(42,"End of no passing for vehicles over 3.5 tonnes")]:
            self.assertEqual(rows[i]["name_en"],name)
        for row in rows:
            for key in ("meaning_en","meaning_fr","name_en","name_fr","category"): self.assertTrue(row[key])

    def test_track_splits_no_leakage_and_reproducible(self):
        rows=[{"label":c,"track":str(t),"path":f"{c}_{t}_{f}"} for c in range(43) for t in range(5) for f in range(3)]
        split=split_tracks(rows)
        keys=lambda part:{(r["label"],r["track"]) for r in split[part]}
        self.assertFalse(keys("train")&keys("val"))
        self.assertEqual(split,split_tracks(rows))
        self.assertEqual(len(split["train"])+len(split["val"]),len(rows))
        self.assertEqual({r["label"] for r in split["val"]},set(range(43)))

    def test_official_detector_test_untouched(self):
        self.assertTrue(all(scene_partition(i)=="test" for i in range(600,900)))
        self.assertEqual(sum(scene_partition(i)=="val" for i in range(600)),120)
        for start in range(0,600,30):
            self.assertEqual(len({scene_partition(i) for i in range(start,start+30)}),1)


class TrackerTests(unittest.TestCase):
    def obs(self,box,probs): return {"box":box,"probabilities":probs}

    def test_tracks_do_not_mix_probabilities(self):
        tracker=Tracker(alpha=.5)
        first=tracker.update([self.obs((0,0,10,10),[1.,0.]),self.obs((30,0,40,10),[0.,1.])])
        second=tracker.update([self.obs((31,0,41,10),[.2,.8]),self.obs((1,0,11,10),[.8,.2])])
        self.assertEqual([r["track_id"] for r in second],[2,1])
        self.assertEqual(second[0]["probabilities"],[.1,.9])

    def test_expiry_and_one_to_one(self):
        tracker=Tracker(max_age=1)
        tracker.update([self.obs((0,0,10,10),[1.,0.])])
        result=tracker.update([self.obs((0,0,10,10),[1.,0.]),self.obs((0,0,10,10),[1.,0.])])
        self.assertEqual(len({r["track_id"] for r in result}),2)
        tracker.update([]); tracker.update([])
        self.assertFalse(tracker.tracks)

    def test_eval_one_to_one_and_iou_rule(self):
        preds=[{"box":(0,0,10,10)}]*2
        pairs,used_p,used_t=match_boxes(preds,[(0,0,10,10,14)],.5)
        self.assertEqual(len(pairs),1)


if __name__=="__main__": unittest.main()
