"""Stereo association and measured overlays using simulated detections and real geometry."""
from collections import deque
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from live_pipeline import StereoPipeline, TrackedMeasurement, load_image
from measurement import read_json
from measurement_demo import create_demo
from stereo_tracking import Detection, StereoTrack


class StereoTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        calibration, manifest = create_demo(cls.root / "synthetic")
        cls.fixture = manifest.parent
        cls.specs = read_json(manifest)["frames"]
        cls.pipeline = StereoPipeline(cls.root, read_json(calibration))
        data = cls.pipeline.data
        cls.transforms = (np.array(data["left_camera_rectification_transform"]),
                          np.array(data["right_camera_rectification_transform"]), cls.pipeline.p1, cls.pipeline.p2)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    @staticmethod
    def prediction(frame, side):
        box = frame[side]["detections"][0]["xyxy"]
        return Detection(tuple(box), .91)

    def test_dual_view_pairing_and_id_survive_short_occlusion(self):
        tracker = StereoTrack()
        rig = self.pipeline.rig
        target = tuple(self.prediction(self.specs[0], side) for side in ("left", "right"))

        def distractor(detection, shift):
            return Detection(tuple(c + shift if i % 2 else c for i, c in enumerate(detection.box)), .98)

        pair, state = tracker.update(([target[0], distractor(target[0], 90)], [target[1]]), rig, self.transforms, 0.)
        self.assertEqual((pair, state, tracker.id), ((0, 0), "tracking", 1))
        self.assertEqual(tracker.update(([target[0]], []), rig, self.transforms, .15), (None, "lost"))
        pair, state = tracker.update(([target[0]], [target[1]]), rig, self.transforms, .3)
        self.assertEqual((pair, state, tracker.id), ((0, 0), "tracking", 1))
        pair, state = tracker.update(([distractor(target[0], 160)], [distractor(target[1], 160)]),
                                     rig, self.transforms, .7)
        self.assertEqual((pair, state, tracker.id), (None, "lost", 1))
        pair, state = tracker.update(([distractor(target[0], 160)], [distractor(target[1], 160)]),
                                     rig, self.transforms, 1.5)
        self.assertEqual((pair, state, tracker.id), ((0, 0), "tracking", 2))

    def test_ambiguous_pairs_stay_unmeasured(self):
        tracker = StereoTrack()
        a, b = (self.prediction(self.specs[0], side) for side in ("left", "right"))
        # Identical scores and geometric support intentionally make the association ambiguous.
        self.assertEqual(tracker.update(([a, a], [b]), self.pipeline.rig, self.transforms, 0.),
                         (None, "ambiguous"))
        self.assertIsNone(tracker.id)

    def test_model_boxes_feed_original_pixel_geometry_and_reset_on_target_change(self):
        class SavedDetector:
            def __init__(self):
                self.outputs = deque()

            def detect(self, _image):
                return self.outputs.popleft()

        measure = TrackedMeasurement(self.root / "never-opened.onnx", "keyboard")
        measure.detector = SavedDetector()
        rig = self.pipeline.rig

        def submit(index, specs, epoch=0, lost=False):
            eyes = [load_image(self.fixture / specs[side]["image"]) for side in ("left", "right")]
            measure.detector.outputs.extend([[self.prediction(specs, "left")],
                                             [] if lost else [self.prediction(specs, "right")]])
            packet, _ = measure(index, str(index), 1, epoch, index * .22, eyes, rig, self.transforms)
            return packet["measurement"]

        reports = [submit(i, spec) for i, spec in enumerate(self.specs)]
        current = reports[-1]
        self.assertTrue(all(r["accepted"] for r in reports), [r["reason"] for r in reports])
        self.assertEqual({r["tracking"]["id"] for r in reports}, {1})
        self.assertEqual(current["precise"]["frames"], 5)
        self.assertAlmostEqual(current["precise"]["length"], 280, delta=.75)
        self.assertAlmostEqual(current["precise"]["width"], 115, delta=.75)
        self.assertTrue(all(boxes[0]["tracked"] for boxes in current["tracking"]["boxes"]))
        self.assertTrue(all(img.startswith("data:image/jpeg;") for img in current["tracking"]["images"]))
        lost = submit(5, self.specs[-1], lost=True)
        self.assertFalse(lost["accepted"])
        self.assertIsNone(lost["length"])
        self.assertIsNone(lost["precise"])
        self.assertEqual(lost["tracking"]["state"], "lost")
        reset = submit(6, self.specs[-1], epoch=1)
        self.assertEqual(reset["tracking"]["id"], 2)
        self.assertEqual(reset["preciseCount"], 1)
        self.assertEqual(len(reset["frames"]), 1)

    def test_uncalibrated_detections_display_without_publishing_size(self):
        measure = TrackedMeasurement(self.root / "never-opened.onnx", "keyboard")
        spec = self.specs[0]
        predictions = iter([[self.prediction(spec, side)] for side in ("left", "right")])

        class Detector:
            def detect(self, _image):
                return next(predictions)

        measure.detector = Detector()
        eyes = [load_image(self.fixture / spec[side]["image"]) for side in ("left", "right")]
        packet, _ = measure(1, "one", 0, 0, 0, eyes, None, None)
        result = packet["measurement"]
        self.assertEqual(result["tracking"]["state"], "waiting_calibration")
        self.assertTrue(result["tracking"]["boxes"][0])
        self.assertIsNone(result["length"])


if __name__ == "__main__":
    unittest.main()
