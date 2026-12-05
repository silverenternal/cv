"""Stereo association and measured overlays using simulated detections and real geometry."""
from collections import deque
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from live_pipeline import StereoPipeline, TrackedMeasurement, cv2, encode_preview, load_image
from measurement import read_json
from measurement_demo import create_demo
from stereo_tracking import Detection, StereoFlow, StereoTrack


class StereoTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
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

    def test_higher_confidence_partial_box_cannot_win_stereo_pairing(self):
        left, right = (self.prediction(self.specs[0], side) for side in ("left", "right"))
        x1, y1, x2, y2 = right.box
        inset = (x2 - x1) // 3
        partial = Detection((x1 + inset, y1, x2 - inset, y2), .99)
        tracker = StereoTrack()
        rig = self.pipeline.rig
        self.assertEqual(tracker.update(([left], [partial, right]), rig, self.transforms, 0.),
                         ((0, 1), "tracking"))
        tracker.reset()
        self.assertEqual(tracker.update(([left], [partial]), rig, self.transforms, 0.), (None, "unpaired"))

    def test_abrupt_stereo_disparity_change_requires_a_yolo_frame(self):
        tracker = StereoTrack()
        left = Detection((400, 270, 528, 358), .87)
        right = Detection((310, 270, 438, 358), .81)
        shifted = Detection((275, 270, 403, 358), .81)
        rig = self.pipeline.rig
        self.assertEqual(tracker.update(([left], [right]), rig, self.transforms, 0.), ((0, 0), "tracking"))
        self.assertEqual(tracker.update(([left], [shifted]), rig, self.transforms, .2, detector_frame=False),
                         (None, "lost"))
        self.assertEqual(tracker.update(([left], [shifted]), rig, self.transforms, .2), ((0, 0), "tracking"))
        self.assertEqual(tracker.id, 1)

    def test_optical_flow_uses_a_local_pyramid_and_preserves_image_coordinates(self):
        image = np.zeros((360, 640), np.uint8)
        rng = np.random.default_rng(101)
        image[142:215, 234:357] = rng.integers(40, 250, size=(73, 123), dtype=np.uint8)
        moved = cv2.warpAffine(image, np.float32([[1, 0, 8], [0, 1, -5]]), (640, 360))
        box = np.array([234, 142, 357, 215])
        with patch.object(cv2, "calcOpticalFlowPyrLK", wraps=cv2.calcOpticalFlowPyrLK) as lk:
            result = StereoFlow.move_box(image, moved, box)
        np.testing.assert_allclose(result, box + [8, -5, 8, -5], atol=.2)
        self.assertEqual(lk.call_count, 2)
        for call in lk.call_args_list:
            self.assertLess(call.args[0].size, .55 * image.size)

    def test_one_weak_yolo_box_can_reach_geometry_only_with_a_recent_stereo_match(self):
        spec = self.specs[0]
        sides = ("left", "right")
        eyes = [load_image(self.fixture / spec[side]["image"]) for side in sides]
        boxes = [self.prediction(spec, side) for side in sides]
        for image, detection in zip(eyes, boxes):
            x1, y1, x2, y2 = detection.box
            for x in np.linspace(x1 + .23 * (x2 - x1), x2 - .23 * (x2 - x1), 7):
                cv2.line(image, (round(x), round(y1 + .32 * (y2 - y1))),
                         (round(x), round(y2 - .32 * (y2 - y1))), (90, 90, 90), 5)
        low = Detection(boxes[1].box, .41)
        left_low = Detection(boxes[0].box, .41)
        detector_outputs = iter([[boxes[0]], [low], [boxes[0]], [boxes[1]],
                                 [boxes[0]], [low], [left_low], [low], [boxes[0]], [low]])

        class SavedDetector:
            def detect(self, _image):
                return next(detector_outputs)

        measurement = TrackedMeasurement(self.root / "unused.onnx", "keyboard", detect_every=1, neural=True)
        measurement.detector = SavedDetector()

        def submit(sequence, timestamp):
            frame, _ = measurement(sequence, str(sequence), 1, 0, timestamp, eyes,
                                   self.pipeline.rig, self.transforms)
            return frame

        self.assertIsNone(submit(1, 0.)["_fusion"])
        initial = submit(2, .1)
        checked = submit(3, .3)
        self.assertIsNotNone(initial["_fusion"])
        self.assertIsNotNone(checked["_fusion"])
        self.assertIsNotNone(initial["_fusion"].scene)
        self.assertIsNone(checked["_fusion"].scene)
        self.assertEqual(checked["measurement"]["tracking"]["source"], "yolo_stereo")
        self.assertEqual(checked["measurement"]["tracking"]["boxes"][1][0]["confidence"], .41)
        self.assertEqual(checked["measurement"]["tracking"]["verifiedSince"], 2)
        self.assertIsNone(submit(4, .5)["_fusion"])
        self.assertIsNone(submit(5, 1.15)["_fusion"])

    def test_texture_resolves_same_row_distractor_and_rejects_wrong_pair(self):
        tracker = StereoTrack()
        left = Detection((400, 270, 528, 358), .87)
        true = Detection((310, 270, 438, 358), .81)
        decoy = Detection((150, 270, 278, 358), .97)
        left_image = np.zeros((640, 960, 3), np.uint8)
        right_image = np.zeros_like(left_image)
        columns = np.broadcast_to(np.where(np.arange(128) % 26 < 13, 190, 45), (88, 128))
        rows = np.broadcast_to(np.where(np.arange(88)[:, None] % 20 < 10, 175, 30), (88, 128))
        for image, detection, pattern in ((left_image, left, columns), (right_image, true, columns),
                                          (right_image, decoy, rows)):
            x1, y1, x2, y2 = detection.box
            image[y1:y2, x1:x2] = pattern[:, :, None]
        rig = self.pipeline.rig
        pair, state = tracker.update(([left], [decoy, true]), rig, self.transforms, 0,
                                     images=(left_image, right_image))
        self.assertEqual((pair, state), ((0, 1), "tracking"))
        self.assertGreater(tracker.appearance, .8)
        tracker.reset()
        self.assertEqual(tracker.update(([left], [decoy]), rig, self.transforms, .3,
                                        images=(left_image, right_image)), (None, "appearance_mismatch"))

    def test_target_with_new_appearance_cannot_inherit_id_or_measurement_history(self):
        tracker = StereoTrack()
        boxes = [Detection((400, 270, 528, 358), .91), Detection((310, 270, 438, 358), .91)]
        horizontal = np.broadcast_to(np.where(np.arange(88)[:, None] % 20 < 10, 190, 45), (88, 128))
        vertical = np.broadcast_to(np.where(np.arange(128) % 26 < 13, 190, 45), (88, 128))

        def images(pattern):
            pair = [np.zeros((640, 960, 3), np.uint8) for _ in boxes]
            for eye, detection in zip(pair, boxes):
                x1, y1, x2, y2 = detection.box
                eye[y1:y2, x1:x2] = pattern[:, :, None]
            return pair

        observations = ([boxes[0]], [boxes[1]])
        args = (observations, self.pipeline.rig, self.transforms)
        self.assertEqual(tracker.update(*args, 0., images=images(horizontal)), ((0, 0), "tracking"))
        self.assertEqual(tracker.update(*args, .2, images=images(vertical), detector_frame=False),
                         (None, "identity_mismatch"))
        self.assertEqual(tracker.update(*args, .4, images=images(vertical)), (None, "identity_mismatch"))
        self.assertEqual(tracker.id, 1)
        self.assertEqual(tracker.update(*args, 1.1, images=images(vertical)), ((0, 0), "tracking"))
        self.assertEqual(tracker.id, 2)

    def test_model_boxes_feed_original_pixel_geometry_and_reset_on_target_change(self):
        class SavedDetector:
            def __init__(self):
                self.outputs = deque()

            def detect(self, _image):
                return self.outputs.popleft()

        measure = TrackedMeasurement(self.root / "never-opened.onnx", "keyboard", detect_every=1)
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
        self.assertTrue(all(encode_preview(img).startswith("data:image/jpeg;") for img in current["tracking"]["images"]))
        lost = submit(5, self.specs[-1], lost=True)
        self.assertFalse(lost["accepted"])
        self.assertIsNone(lost["length"])
        self.assertIsNone(lost["precise"])
        self.assertEqual(lost["tracking"]["state"], "lost")
        self.assertIsNone(lost["tracking"]["verifiedSince"])
        reacquired = submit(6, self.specs[-1])
        self.assertEqual(reacquired["tracking"]["id"], 1)
        self.assertEqual(reacquired["tracking"]["verifiedSince"], 6)
        reset = submit(7, self.specs[-1], epoch=1)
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

    def test_keyframes_reduce_detector_calls_and_keep_full_resolution_fit(self):
        frame = self.specs[0]
        originals, boxes = [], []
        for side in ("left", "right"):
            image = load_image(self.fixture / frame[side]["image"])
            box = self.prediction(frame, side).box
            x1, y1, x2, y2 = box
            for y in np.linspace(y1 + .25 * (y2 - y1), y2 - .25 * (y2 - y1), 5):
                for x in np.linspace(x1 + .20 * (x2 - x1), x2 - .20 * (x2 - x1), 9):
                    cv2.circle(image, (round(x), round(y)), 3, (90, 90, 90), -1)
            originals.append(image)
            boxes.append(box)

        class CountedDetector:
            def __init__(self):
                self.calls, self.shift = 0, 0

            def detect(self, _image):
                box = boxes[self.calls % 2]
                self.calls += 1
                return [Detection(tuple(n + self.shift if i % 2 == 0 else n for i, n in enumerate(box)), .91)]

        measure = TrackedMeasurement(self.root / "never-opened.onnx", "keyboard", detect_every=3)
        measure.detector = CountedDetector()
        reports = []
        for i in range(10):
            measure.detector.shift = i * 2
            images = [cv2.warpAffine(eye, np.float32([[1, 0, i*2], [0, 1, 0]]),
                                     eye.shape[1::-1], borderValue=(39, 39, 39)) for eye in originals]
            packet, _ = measure(i, str(i), 1, 0, i*.16, images, self.pipeline.rig, self.transforms)
            reports.append(packet["measurement"])
        self.assertEqual(measure.detector.calls, 8)
        self.assertEqual([r["tracking"]["source"] for r in reports], ["yolo", "flow", "flow"] * 3 + ["yolo"])
        self.assertEqual({r["tracking"]["id"] for r in reports}, {1})
        self.assertTrue(all(r["accepted"] for r in reports), [r["reason"] for r in reports])
        np.testing.assert_allclose([r["length"] for r in reports], 280, atol=1)
        np.testing.assert_allclose([r["width"] for r in reports], 115, atol=.75)
        # A blank second view destroys flow support and triggers detection again.
        measure.detector = CountedDetector()
        images[1] = np.full_like(images[1], 39)
        with patch.object(cv2, "grabCut", side_effect=AssertionError("the lost frame must not block the tracker")):
            packet, _ = measure(10, "lost", 1, 0, 1.6, images, self.pipeline.rig, self.transforms)
        self.assertEqual(measure.detector.calls, 2)
        self.assertFalse(packet["measurement"]["accepted"])
        self.assertIsNone(packet["measurement"]["width"])
        self.assertIn("右目 · 目标框内的边缘对比度不足", packet["measurement"]["reason"])


if __name__ == "__main__":
    unittest.main()
