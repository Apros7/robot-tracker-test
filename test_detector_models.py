import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import detector_models as dm


def make_model(root, name, model_type="rfdetr-seg-nano", robot=None, weights=True, size=312):
    folder = root / name
    folder.mkdir()
    if weights:
        (folder / "weights.pth").write_bytes(b"w")
    (folder / "model_type.json").write_text(json.dumps({"model_type": model_type}))
    (folder / "class_names.txt").write_text("background_class1\nmetal\n")
    (folder / "inference_config.json").write_text(json.dumps(
        {"network_input": {"training_input_size": {"height": size, "width": size}}}))
    if robot is not None:
        (folder / "robot.json").write_text(json.dumps(robot))
    return folder


class ModelFolderTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_reads_a_roboflow_package(self):
        m = dm.read(make_model(self.root, "seg", robot={"rotate": 90, "confidence": 0.3}))
        self.assertEqual((m["cls"], m["seg"], m["classes"], m["resolution"]), ("RFDETRSegNano", True, ["metal"], 312))
        self.assertEqual((m["rotate"], m["confidence"], m["sam"]), (90, 0.3, False))

    def test_box_model_defaults(self):
        m = dm.read(make_model(self.root, "box", model_type="rfdetr-small", size=512))
        self.assertEqual((m["cls"], m["seg"], m["rotate"], m["confidence"], m["sam"]), ("RFDETRSmall", False, 0, 0.40, True))

    def test_lists_only_complete_models_and_skips_pushes_in_progress(self):
        make_model(self.root, "good")
        make_model(self.root, "incomplete", weights=False)
        make_model(self.root, "next.partial")
        make_model(self.root, "odd", model_type="yolo")
        (self.root / "sam2.1_t.pt").write_bytes(b"x")
        self.assertEqual([m["name"] for m in dm.list_models(self.root)], ["good"])

    def test_select_remembers_a_usable_model_only(self):
        make_model(self.root, "good")
        sel = self.root / "selected.txt"
        self.assertEqual(dm.selected(sel), dm.DEFAULT_MODEL)
        dm.select("good", self.root, sel)
        self.assertEqual(dm.selected(sel), "good")
        for bad in ("missing", "../good", ""):
            with self.assertRaises((ValueError, OSError)):
                dm.select(bad, self.root, sel)
        self.assertEqual(dm.selected(sel), "good")


class UnrotateTest(unittest.TestCase):
    def test_points_turned_back_for_every_quarter_turn(self):
        import cv2
        import live
        h, w = 5, 8
        img = np.zeros((h, w), np.uint8)
        img[1, 6] = 255   # the point (x 6, y 1)
        for rotate, code in live.TURNS.items():
            turned = cv2.rotate(img, code)
            y, x = np.argwhere(turned)[0]
            back = live.unrotate_points(np.array([[x, y]], np.float32), rotate, w, h)
            self.assertEqual(back.tolist(), [[6.0, 1.0]], rotate)



class PreprocessTest(unittest.TestCase):
    def test_reads_preprocess_defaults_and_modes(self):
        root = Path(tempfile.mkdtemp())
        m0 = dm.read(make_model(root, "m0"))
        self.assertEqual(m0["preprocess"], {"mode": "stretch"})
        m1 = dm.read(make_model(root, "m1", robot={"preprocess": {"mode": "letterbox"}}))
        self.assertEqual(m1["preprocess"], {"mode": "letterbox", "pad_value": 114})
        m2 = dm.read(make_model(root, "m2", robot={"preprocess": {"mode": "tile2x1", "overlap": 0.15}}))
        self.assertEqual(m2["preprocess"], {"mode": "tile2x1", "overlap": 0.15})
        with self.assertRaises(ValueError):
            dm.read(make_model(root, "bad", robot={"preprocess": {"mode": "bogus"}}))

    def test_reads_optimize_options(self):
        root = Path(tempfile.mkdtemp())
        self.assertIsNone(dm.read(make_model(root, "o0"))["optimize"])
        self.assertEqual(dm.read(make_model(root, "o1", robot={"optimize": True}))["optimize"],
                         {"dtype": "float16", "compile": True, "backend": None})
        self.assertEqual(dm.read(make_model(root, "o2", robot={"optimize": {"dtype": "float16", "compile": True, "backend": "cudagraph"}}))["optimize"],
                         {"dtype": "float16", "compile": True, "backend": "cudagraph"})
        with self.assertRaises(ValueError):
            dm.read(make_model(root, "obad", robot={"optimize": {"dtype": "int4"}}))

    def test_letterbox_and_tile2x1_mask_roundtrip(self):
        import live
        img = np.full((100, 200, 3), 70, np.uint8)
        padded, (px, py, w, h) = live.letterbox_image(img, pad_value=114)
        self.assertEqual((padded.shape, px, py, w, h), ((200, 200, 3), 0, 50, 200, 100))
        self.assertEqual(int(padded[0, 0, 0]), 114)
        boxes = live.tile2x1_boxes(200, 100, overlap=0.20)
        self.assertEqual(len(boxes), 2)
        m_left = np.zeros((100, 120), bool); m_left[30:60, 60:120] = True
        m_right = np.zeros((100, 120), bool); m_right[30:60, 0:60] = True
        merged = live.merge_tile_masks([(boxes[0], [{"mask": m_left, "score": 0.8}]),
                                        (boxes[1], [{"mask": m_right, "score": 0.7}])], 100, 200)
        self.assertEqual(len(merged), 1)
        self.assertEqual(int(merged[0]["mask"].sum()), 2400)


if __name__ == "__main__":
    unittest.main()
