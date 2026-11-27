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


if __name__ == "__main__":
    unittest.main()
