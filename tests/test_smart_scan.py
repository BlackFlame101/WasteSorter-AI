import unittest
import numpy as np
from app.smart_scan import locate, detector


class SmartScanTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.full((240,320,3),90,np.uint8)
        self.item = self.ref.copy()
        self.item[60:180,145:175] = 210

    def test_exposure_and_empty(self):
        for shift in (0,15,40):
            self.assertNotIn("box",locate(self.ref,self.ref+shift))

    def test_crop_and_removal(self):
        x,y,r,b = locate(self.ref,self.item)["box"]
        self.assertTrue(.35<x<145/320 and 175/320<r<.65 and y<.25 and b>.75)
        self.assertNotIn("box",locate(self.ref,self.ref))

    def test_face_mask(self):
        self.assertFalse(detector().empty())
        self.assertNotIn("box",locate(self.ref,self.item,[(100,60,120,120)]))

    def test_two_items(self):
        self.item[60:180,80:110] = 210
        self.assertIn("Several",locate(self.ref,self.item,[])["status"])

    def test_scene_change(self):
        changed = np.random.default_rng(17).integers(0,256,(12,16,3),dtype=np.uint8)
        self.assertIn("recalibrate",locate(self.ref,changed.repeat(20,0).repeat(20,1))["status"])
