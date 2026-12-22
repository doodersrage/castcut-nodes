"""
Castcut node pack tests — plain Python, no ComfyUI or torch needed:

    python3 -m unittest discover -s comfyui-nodes/castcut/tests
    python3 -m pytest comfyui-nodes/castcut/tests

The vectors in tests/vectors/ are written by scripts/castcut-test-vectors.mts from the TypeScript
code the app runs; src/lib/castcut-vectors.test.ts checks the TS side still gives them.
"""

import base64
import importlib.util
import json
import math
import os
import sys
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stdout
import io


def _png_bytes():
    from PIL import Image  # noqa: PLC0415

    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return buf.getvalue()


import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
VECTORS = os.path.join(HERE, "vectors")

spec = importlib.util.spec_from_file_location("castcut_nodes", os.path.join(PACK, "castcut_nodes.py"))
castcut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(castcut)


def load(name):
    with open(os.path.join(VECTORS, name), encoding="utf8") as handle:
        return json.load(handle)["cases"]


def b64(text):
    return np.frombuffer(base64.b64decode(text), dtype=np.uint8)


# Rounded TS numbers (Math.round(x * 100) / 100, Math.round of degrees) can land one step apart
# when V8 and libm disagree in the last bit of a hypot / acos; anything more is a real drift.
ROUNDED_KEYS = {"score", "jointScore", "limbScore", "defining"}


def assert_close(test, expected, actual, path="$"):
    if isinstance(expected, dict):
        test.assertIsInstance(actual, dict, path)
        test.assertEqual(sorted(expected.keys()), sorted(actual.keys()), path)
        for key in expected:
            assert_close(test, expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        test.assertIsInstance(actual, list, path)
        test.assertEqual(len(expected), len(actual), path)
        for index, (e, a) in enumerate(zip(expected, actual)):
            assert_close(test, e, a, f"{path}[{index}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        test.assertEqual(expected, actual, path)
    elif isinstance(expected, (int, float)):
        test.assertIsInstance(actual, (int, float), path)
        key = path.rsplit(".", 1)[-1].split("[")[0]
        if key in ROUNDED_KEYS:
            test.assertLessEqual(abs(expected - actual), 0.0101, path)
        elif key in {"deltaDeg", "tiltDeg"}:
            test.assertLessEqual(abs(expected - actual), 1, path)
        else:
            test.assertTrue(math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-9), f"{path}: {expected} != {actual}")
    else:
        test.fail(f"{path}: unexpected {expected!r}")


def same(expected, actual):
    """Equal up to the last bits of an unrounded float (V8 and libm differ there): every rounded
    score, posture word and verdict must be identical."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and expected.keys() == actual.keys() and all(
            same(expected[k], actual[k]) for k in expected
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(
            same(e, a) for e, a in zip(expected, actual)
        )
    if isinstance(expected, float) and isinstance(actual, float):
        return math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-15)
    return expected == actual and type(expected) is not bool or expected is actual


class PoseScoreVectors(unittest.TestCase):
    def test_matches_typescript(self):
        cases = load("pose-score.json")
        self.assertGreater(len(cases), 40)
        exact = 0
        for case in cases:
            with self.subTest(case["id"]):
                detected = castcut.parse_openpose_json(case["openpose"])
                if case["expected"] is None:
                    self.assertIsNone(detected)
                    continue
                guide = [
                    [{"x": p["x"], "y": p["y"]} if p else None for p in body]
                    for body in case["guide"]["people"]
                ]
                actual = castcut.score_pose_match(
                    guide,
                    case["guide"]["aspect"],
                    detected,
                    case.get("method", "limb-angle"),
                    custom_pose=case.get("customPose") is True,
                )
                assert_close(self, case["expected"], actual)
                exact += same(case["expected"], actual)
        # How many match to 1e-12 (the rest within one rounding step of a rounded score).
        print(f"\npose vectors: {exact}/{len(cases)} identical to the TS output (floats to 1e-12)")

    def test_parse_handles_strings_lists_and_garbage(self):
        frame = {"canvas_width": 100, "canvas_height": 200, "people": [{"pose_keypoints_2d": [10, 20, 1] * 18}]}
        self.assertEqual(castcut.parse_openpose_json(json.dumps([frame]))["people"][0][0], {"x": 0.1, "y": 0.1})
        self.assertIsNone(castcut.parse_openpose_json("not json"))
        self.assertIsNone(castcut.parse_openpose_json([]))
        # Pixels without a canvas can't be normalized.
        self.assertIsNone(castcut.parse_openpose_json({"people": frame["people"]}))


class PickBest(unittest.TestCase):
    def test_follows_pick_better_take(self):
        self.assertEqual(castcut.pick_best_index([0.7, 0.6]), 0)
        self.assertEqual(castcut.pick_best_index([0.6, 0.7]), 1)
        self.assertEqual(castcut.pick_best_index([0.6, 0.6]), 1)  # tie: the later take
        self.assertEqual(castcut.pick_best_index([None, 0.1]), 1)
        self.assertEqual(castcut.pick_best_index([0.1, None]), 0)
        self.assertEqual(castcut.pick_best_index([None, None]), 1)
        self.assertEqual(castcut.pick_best_index([0.2, 0.9, 0.5]), 1)

    def test_node_splits_the_batch(self):
        images = np.stack([np.full((4, 4, 3), 0.1, np.float32), np.full((4, 4, 3), 0.9, np.float32)])
        scores = json.dumps({"results": [{"score": 0.81}, {"score": 0.42}]})
        best, other, index, report = castcut.CastcutPickBest().pick(images, scores)
        self.assertEqual(index, 0)
        self.assertAlmostEqual(float(best[0, 0, 0, 0]), 0.1, places=5)
        self.assertAlmostEqual(float(other[0, 0, 0, 0]), 0.9, places=5)
        parsed = json.loads(report)
        self.assertEqual(parsed["scores"], [0.81, 0.42])
        self.assertEqual((parsed["bestIndex"], parsed["otherIndex"]), (0, 1))


class PoseScoreNode(unittest.TestCase):
    def test_scores_each_frame(self):
        case = next(c for c in load("pose-score.json") if c["id"].startswith("real:") and c["expected"])
        guide = json.dumps({"guide": case["guide"]["people"], "aspect": case["guide"]["aspect"]})
        scores_json, first = castcut.CastcutPoseScore().score([case["openpose"], {"people": []}], guide)
        results = json.loads(scores_json)["results"]
        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(results[0]["score"], case["expected"]["score"], delta=0.0101)
        self.assertEqual(first, results[0]["score"])
        # An empty frame (no canvas, nobody) can't be read.
        self.assertIsNone(results[1])

    def test_bad_guide_fails_clearly(self):
        with self.assertRaises(ValueError):
            castcut.CastcutPoseScore().score([], json.dumps({"guide": []}))


class MaskRepairVectors(unittest.TestCase):
    def test_matches_typescript_exactly(self):
        for case in load("mask-repair.json"):
            with self.subTest(case["id"]):
                w, h = case["width"], case["height"]
                rgba = b64(case["rgba"]).reshape(h, w, 4)
                alpha = b64(case["alpha"]).reshape(h, w)
                result = castcut.repair_subject_mask(alpha, rgba[..., :3], regrow_edges=case["regrowEdges"])
                expected = case["expected"]
                self.assertEqual(result["filledHolePixels"], expected["filledHolePixels"])
                self.assertEqual(result["regrownPixels"], expected["regrownPixels"])
                self.assertEqual(result["backdrop"], expected["backdrop"])
                self.assertEqual(result["plainBackdrop"], expected["plainBackdrop"])
                np.testing.assert_array_equal(result["alpha"].reshape(-1), b64(expected["alpha"]))
                composite = castcut.composite_through_mask(rgba, result["alpha"], case["fill"])
                np.testing.assert_array_equal(composite.reshape(-1), b64(expected["composite"]))

    def test_pure_python_labelling_matches_cv2(self):
        real_cv2 = sys.modules.get("cv2")
        sys.modules["cv2"] = None  # import cv2 -> ImportError: the BFS fallback
        try:
            for case in load("mask-repair.json")[:3]:
                w, h = case["width"], case["height"]
                rgba = b64(case["rgba"]).reshape(h, w, 4)
                result = castcut.repair_subject_mask(
                    b64(case["alpha"]).reshape(h, w), rgba[..., :3], regrow_edges=case["regrowEdges"]
                )
                np.testing.assert_array_equal(result["alpha"].reshape(-1), b64(case["expected"]["alpha"]))
        finally:
            if real_cv2 is None:
                del sys.modules["cv2"]
            else:
                sys.modules["cv2"] = real_cv2

    def test_node_round_trips_comfy_tensors(self):
        case = next(c for c in load("mask-repair.json") if c["id"] == "synthetic:cape-hole-and-arm-gap")
        w, h = case["width"], case["height"]
        rgba = b64(case["rgba"]).reshape(h, w, 4)
        image = (rgba[..., :3].astype(np.float32) / np.float32(255))[None]
        mask = (b64(case["alpha"]).reshape(h, w).astype(np.float32) / np.float32(255))[None]
        composite, repaired, report = castcut.CastcutMaskRepair().repair(image, mask, "#FFFFFF", False)
        expected = b64(case["expected"]["composite"]).reshape(h, w, 4)[..., :3]
        # What SaveImage writes from the composite is the TS composite, byte for byte.
        saved = np.clip(np.float32(255.0) * composite[0], 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(saved, expected)
        self.assertEqual(json.loads(report)["images"][0]["filledHolePixels"], 96)
        self.assertEqual(repaired.shape, (1, h, w))

    def test_fill_parse(self):
        self.assertEqual(castcut.parse_fill("#00b140"), {"r": 0, "g": 177, "b": 64})
        self.assertEqual(castcut.parse_fill("fff"), {"r": 255, "g": 255, "b": 255})
        with self.assertRaises(ValueError):
            castcut.parse_fill("white")


class FaceDistance(unittest.TestCase):
    def test_cosine_per_image_and_no_face(self):
        class Models:
            def get_embeds(self, frame):
                value = int(frame[0, 0, 0])
                return None if value == 0 else np.array([1.0, value / 255.0], dtype=np.float32)

        reference = np.full((1, 2, 2, 3), 1.0, np.float32)
        image = np.stack([np.full((2, 2, 3), 1.0, np.float32), np.zeros((2, 2, 3), np.float32)])
        distances_json, first = castcut.CastcutFaceDistance().measure(Models(), reference, image)
        distances = json.loads(distances_json)["distances"]
        self.assertEqual(distances, [0.0, 100.0])
        self.assertEqual(first, 0.0)

    def test_without_face_analysis_fails_clearly(self):
        with self.assertRaises(RuntimeError):
            castcut.CastcutFaceDistance().measure(object(), np.zeros((1, 2, 2, 3)), np.zeros((1, 2, 2, 3)))


class Report(unittest.TestCase):
    def test_ui_output_and_alternate_save(self):
        with tempfile.TemporaryDirectory() as out_dir:
            fake = types.ModuleType("folder_paths")
            fake.get_output_directory = lambda: out_dir
            fake.get_save_image_path = lambda prefix, base, w, h: (out_dir, prefix, 7, "", prefix)
            sys.modules["folder_paths"] = fake
            try:
                alternate = np.full((1, 3, 2, 3), 0.5, np.float32)
                result = castcut.CastcutReport().report(
                    json.dumps({"kind": "pick-best", "bestIndex": 1}), alternate, "castcut-alt", json.dumps({"a": 1})
                )
            finally:
                del sys.modules["folder_paths"]
            report = result["ui"]["castcut"][0]
            self.assertNotIn("images", result["ui"])
            self.assertEqual(report["bestIndex"], 1)
            self.assertEqual(report["extra"], {"a": 1})
            self.assertEqual(report["alternates"], [{"filename": "castcut-alt_00007_.png", "subfolder": "", "type": "output"}])
            self.assertTrue(os.path.exists(os.path.join(out_dir, "castcut-alt_00007_.png")))


class AudioMatchLevel(unittest.TestCase):
    """A room bed under a talking clip's voice: placed by the voice's spoken level."""

    SR = 16000

    def _db(self, x):
        return 10 * math.log10(float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12)

    def _voice(self):
        # 1 s of "speech" at -20 dB RMS, then 1 s of pause (the level must ignore the pause).
        t = np.arange(self.SR) / self.SR
        speech = 0.1 * math.sqrt(2) * np.sin(2 * math.pi * 220 * t)
        return {"waveform": np.concatenate([speech, np.zeros(self.SR)])[None, None, :], "sample_rate": self.SR}

    def _bed(self, rms):
        rng = np.random.default_rng(1)
        noise = rng.standard_normal(2 * self.SR)
        noise *= rms / np.sqrt(np.mean(noise**2))
        return {"waveform": noise[None, None, :], "sample_rate": self.SR}

    def test_puts_a_quiet_bed_15_db_under_the_spoken_level(self):
        out, gain = castcut.audio_match_level(self._bed(10 ** (-60 / 20)), self._voice(), offset_db=-15)
        self.assertAlmostEqual(self._db(out["waveform"]), -35, delta=0.6)
        self.assertAlmostEqual(gain, 25, delta=0.6)

    def test_turns_a_loud_bed_down(self):
        out, gain = castcut.audio_match_level(self._bed(10 ** (-14 / 20)), self._voice(), offset_db=-15)
        self.assertAlmostEqual(self._db(out["waveform"]), -35, delta=0.6)
        self.assertLess(gain, 0)

    def test_leaves_a_silent_bed_silent_and_caps_the_gain(self):
        silent = {"waveform": np.zeros((1, 1, self.SR)), "sample_rate": self.SR}
        out, gain = castcut.audio_match_level(silent, self._voice())
        self.assertEqual(gain, 0.0)
        self.assertEqual(float(np.abs(out["waveform"]).max()), 0.0)
        _, capped = castcut.audio_match_level(self._bed(10 ** (-68 / 20)), self._voice(), offset_db=0)
        self.assertLessEqual(capped, 40.0)

    def test_node_returns_audio_and_gain(self):
        audio, gain = castcut.CastcutAudioMatchLevel().match(self._bed(10 ** (-50 / 20)), self._voice(), -15)
        self.assertIn("waveform", audio)
        self.assertAlmostEqual(gain, 15, delta=0.6)


class Registration(unittest.TestCase):
    def test_every_node_declares_the_comfy_api(self):
        self.assertEqual(set(castcut.NODE_CLASS_MAPPINGS), set(castcut.NODE_DISPLAY_NAME_MAPPINGS))
        for name, cls in castcut.NODE_CLASS_MAPPINGS.items():
            with self.subTest(name):
                self.assertIn("required", cls.INPUT_TYPES())
                self.assertTrue(callable(getattr(cls(), cls.FUNCTION)))
                self.assertEqual(cls.CATEGORY, "Castcut")

    def test_every_description_carries_the_version_marker(self):
        # The app reads the installed version from object_info's `description`.
        marker = f"[castcut-nodes {castcut.CASTCUT_VERSION}]"
        for name, cls in castcut.NODE_CLASS_MAPPINGS.items():
            with self.subTest(name):
                self.assertTrue(cls.DESCRIPTION.endswith(marker), cls.DESCRIPTION)

    def test_versions_agree(self):
        # pyproject.toml (Comfy Registry), castcut_nodes.py and the app's bundled version.
        import re  # noqa: PLC0415

        with open(os.path.join(PACK, "pyproject.toml"), encoding="utf8") as handle:
            pyproject = handle.read()
        match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), castcut.CASTCUT_VERSION)
        app_constant = os.path.join(PACK, "..", "..", "src", "lib", "castcut-nodes-setup.ts")
        if os.path.exists(app_constant):  # absent in the standalone repo
            with open(app_constant, encoding="utf8") as handle:
                app = handle.read()
            self.assertIn(f"CASTCUT_NODES_BUNDLED_VERSION = '{castcut.CASTCUT_VERSION}'", app)

    def test_package_init_exports_the_mappings(self):
        # ComfyUI imports a custom_nodes folder as a package (`castcut/__init__.py`).
        spec_pkg = importlib.util.spec_from_file_location(
            "castcut_pkg", os.path.join(PACK, "__init__.py"), submodule_search_locations=[PACK]
        )
        package = importlib.util.module_from_spec(spec_pkg)
        sys.modules["castcut_pkg"] = package
        try:
            spec_pkg.loader.exec_module(package)
        finally:
            del sys.modules["castcut_pkg"]
        self.assertEqual(set(package.NODE_CLASS_MAPPINGS), set(castcut.NODE_CLASS_MAPPINGS))
        self.assertEqual(package.__version__, castcut.CASTCUT_VERSION)



class RouteHelperTests(unittest.TestCase):
    """The pure parts of the HTTP routes (castcut_nodes.py, "HTTP routes")."""

    def test_routes_are_not_registered_outside_comfyui(self):
        self.assertFalse(castcut.ROUTES_REGISTERED)
        self.assertEqual(castcut.info_payload()["version"], castcut.CASTCUT_VERSION)

    def test_safe_ref_path_stays_inside_the_folder(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "day"))
            self.assertEqual(
                castcut.safe_ref_path(root, "a.png", "day"),
                os.path.join(os.path.realpath(root), "day", "a.png"),
            )
            for name, sub in [
                ("../secret.png", ""),
                ("a.png", "../.."),
                ("a.png", "day/../../etc"),
                ("..", ""),
                ("", ""),
                ("a\x00.png", ""),
                ("sub\\a.png", ""),
            ]:
                with self.assertRaises(ValueError, msg=(name, sub)):
                    castcut.safe_ref_path(root, name, sub)
            # A symlink out of the folder is refused too.
            outside = tempfile.mkdtemp()
            try:
                os.symlink(outside, os.path.join(root, "link"))
                with self.assertRaises(ValueError):
                    castcut.safe_ref_path(root, "x.png", "link")
            finally:
                os.rmdir(outside)

    def test_rotation_matches_comfy_image_rotate(self):
        # torch.rot90(image, k, dims=[2, 1]) on B×H×W×C: 90 degrees turns clockwise.
        image = np.arange(6).reshape(2, 3, 1)
        self.assertEqual(castcut.rotate_like_comfy(image, "none").tolist(), image.tolist())
        self.assertEqual(
            castcut.rotate_like_comfy(image, "90 degrees")[..., 0].tolist(), [[3, 0], [4, 1], [5, 2]]
        )
        self.assertEqual(
            castcut.rotate_like_comfy(image, "270 degrees")[..., 0].tolist(), [[2, 5], [1, 4], [0, 3]]
        )
        with self.assertRaises(ValueError):
            castcut.rotation_turns("45 degrees")

    def test_content_input_name_matches_the_app(self):
        # src/lib/comfy-input-name.ts contentAddressedInputName: "<prefix>-<16 hex><ext>".
        self.assertEqual(
            castcut.content_input_name("face-check", ".png", "ABCDEF0123456789ffff"),
            "face-check-abcdef0123456789.png",
        )
        for bad in [("a/b", ".png", "0" * 64), ("a", "png", "0" * 64), ("a", ".png", "xyz")]:
            with self.assertRaises(ValueError, msg=bad):
                castcut.content_input_name(*bad)

    def test_cosine_face_distance_is_face_embed_distance(self):
        self.assertEqual(castcut.cosine_face_distance([1, 0], None), 100.0)
        self.assertEqual(castcut.cosine_face_distance([1, 2], [1, 2]), 0.0)
        self.assertAlmostEqual(castcut.cosine_face_distance([1, 0], [0, 1]), 1.0)
        self.assertAlmostEqual(castcut.cosine_face_distance([1, 0], [1, 1]), 1 - 1 / math.sqrt(2))

    def test_face_boxes_are_largest_first_and_clamped(self):
        faces = [{"bbox": [10, 10, 20, 20]}, {"bbox": [-5, 50, 105, 130]}]
        self.assertEqual(
            castcut.face_boxes(faces, 100, 120),
            [
                {"x": 0, "y": 50, "width": 100, "height": 70},
                {"x": 10, "y": 10, "width": 10, "height": 10},
            ],
        )

    def test_fingerprint_changes_with_nodes_or_models_only(self):
        base = castcut.object_info_fingerprint(["A", "B"], {"loras": ["x.safetensors"]})
        self.assertEqual(base, castcut.object_info_fingerprint(["B", "A"], {"loras": ["x.safetensors"]}))
        self.assertNotEqual(base, castcut.object_info_fingerprint(["A"], {"loras": ["x.safetensors"]}))
        self.assertNotEqual(base, castcut.object_info_fingerprint(["A", "B"], {"loras": ["y.safetensors"]}))

    def test_analyze_request_with_a_fake_analyzer(self):
        class Fake:
            def __init__(self):
                self.calls = []

            def embedding(self, rgb, provider):
                self.calls.append(provider)
                return None if rgb.mean() < 10 else np.array([1.0, float(rgb.mean() > 200)])

            def faces(self, rgb, provider):
                return [{"bbox": [1, 2, 3, 5]}] if rgb.shape[0] > rgb.shape[1] else []

        def png(value, size=(4, 4)):
            import io  # noqa: PLC0415

            from PIL import Image  # noqa: PLC0415

            buffer = io.BytesIO()
            Image.new("RGB", size, (value, value, value)).save(buffer, "PNG")
            return {"data": base64.b64encode(buffer.getvalue()).decode()}

        fake = Fake()
        result = castcut.analyze_request(
            {"op": "face-distance", "reference": png(100), "images": [png(100), png(250), png(0)]},
            fake,
        )
        self.assertEqual(result["distances"][0], 0.0)
        self.assertEqual(result["distances"][2], 100.0)
        self.assertEqual(fake.calls[0], "CPU")
        self.assertEqual(
            castcut.analyze_request({"op": "face-distance", "reference": png(0), "images": []}, fake),
            {"op": "face-distance", "error": "no-face-in-reference"},
        )
        # Wide picture: no face as is, found after a quarter turn; the search stops there.
        boxes = castcut.analyze_request(
            {
                "op": "face-boxes",
                "image": png(100, (8, 4)),
                "rotations": ["none", "90 degrees", "270 degrees"],
            },
            fake,
        )
        self.assertEqual([r["rotation"] for r in boxes["results"]], ["none", "90 degrees"])
        self.assertEqual(boxes["results"][1]["boxes"], [{"x": 1, "y": 2, "width": 2, "height": 3}])
        for bad in [{"op": "nope"}, {"op": "face-boxes", "provider": "TPU", "image": png(1)}]:
            with self.assertRaises(ValueError):
                castcut.analyze_request(bad, fake)


class RouteHelperTests13(unittest.TestCase):
    """1.3.0: face probe, input delete, health (castcut_nodes.py, "HTTP routes")."""

    def test_probe_faces_follows_face_bounding_box_indexes(self):
        rgb = np.zeros((100, 200, 3), dtype=np.uint8)
        big = {"bbox": [100, 10, 140, 50]}
        small = {"bbox": [10, 10, 30, 30]}
        seen = []

        def embed(crop):
            seen.append(crop.shape[:2])
            return np.array([1.0, 0.0]) if crop.shape[1] > 50 else np.array([0.0, 1.0])

        faces = castcut.probe_faces(rgb, [small, big], embed, np.array([1.0, 0.0]))
        # Largest first, padded by 30% of the box: 100 - 12 = 88; 10 - 6 = 4.
        self.assertEqual([f["x"] for f in faces], [88, 4])
        self.assertEqual(faces[0]["distance"], 0.0)
        self.assertAlmostEqual(faces[1]["distance"], 1.0)
        self.assertEqual(seen[0], (62, 64))  # top clamps to 0: 0..62
        # One face answers both indexes; none is an empty probe.
        self.assertEqual(len({f["x"] for f in castcut.probe_faces(rgb, [big], embed, [1, 0])}), 1)
        self.assertEqual(castcut.probe_faces(rgb, [], embed, [1, 0]), [])

    def test_plan_input_delete_keeps_new_queued_and_strange_names(self):
        import time  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as root:
            now = time.time()
            for name, age in [("old-a.png", 10), ("old-b.png", 10), ("queued.png", 10), ("new.png", 0.5)]:
                path = os.path.join(root, name)
                with open(path, "wb") as handle:
                    handle.write(b"x")
                os.utime(path, (now - age * 86_400, now - age * 86_400))
            delete, skipped = castcut.plan_input_delete(
                ["old-a.png", "old-a.png", "queued.png", "new.png", "gone.png", "../x.png", "old-b.png"],
                root,
                json.dumps({"1": {"inputs": {"image": "queued.png"}}}),
                now,
                0,  # asked for no minimum: the one-day floor still holds
            )
            self.assertEqual(sorted(os.path.basename(p) for p in delete), ["old-a.png", "old-b.png"])
            self.assertEqual(
                {s["name"]: s["reason"] for s in skipped},
                {
                    "queued.png": "in-queue",
                    "new.png": "too-new",
                    "gone.png": "missing",
                    "../x.png": "invalid-name",
                },
            )

    def test_health_and_info_without_comfyui(self):
        health = castcut.health_payload({"running": 0, "pending": 2})
        self.assertEqual(health["queue"], {"running": 0, "pending": 2})
        self.assertFalse(health["dwpose"])
        info = castcut.info_payload()
        self.assertIn("input-delete", info["routes"])
        self.assertEqual(info["analyze"]["ops"], list(castcut.ANALYZE_OPS))

    def test_pose_op_without_dwpose_says_so(self):
        class NoPose:
            def available(self):
                return False

        import io  # noqa: PLC0415

        from PIL import Image  # noqa: PLC0415

        buffer = io.BytesIO()
        Image.new("RGB", (4, 4)).save(buffer, "PNG")
        image = {"data": base64.b64encode(buffer.getvalue()).decode()}
        self.assertEqual(
            castcut.analyze_request({"op": "pose", "image": image}, None, NoPose()),
            {"op": "pose", "error": "no-dwpose"},
        )


class RouteHelperTests14(unittest.TestCase):
    """1.4.0: usage counts, png text, person poses' guards."""

    def setUp(self):
        castcut.USAGE.clear()

    def test_usage_counts_served_errors_and_average(self):
        castcut.record_usage("analyze:pose", True, 300)
        castcut.record_usage("analyze:pose", True, 500)
        castcut.record_usage("analyze:pose", False, 100)
        castcut.record_usage("stage", True, 4)
        routes = castcut.usage_payload()["routes"]
        pose = routes["analyze:pose"]
        self.assertEqual({k: pose[k] for k in ("served", "errors", "avgMs")},
                         {"served": 2, "errors": 1, "avgMs": 300.0})
        self.assertEqual(list(routes), ["analyze:pose", "stage"])

    def test_png_text_reads_chunks_not_pixels(self):
        from PIL import Image  # noqa: PLC0415
        from PIL.PngImagePlugin import PngInfo  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as root:
            meta = PngInfo()
            meta.add_text("prompt", json.dumps({"1": {"class_type": "KSampler"}}))
            meta.add_text("workflow", "{}")
            path = os.path.join(root, "still.png")
            Image.new("RGB", (8, 8)).save(path, pnginfo=meta)
            chunks = castcut.png_text(path)
            self.assertEqual(json.loads(chunks["prompt"])["1"]["class_type"], "KSampler")
            self.assertEqual(chunks["workflow"], "{}")
            bare = os.path.join(root, "bare.png")
            Image.new("RGB", (8, 8)).save(bare)
            self.assertEqual(castcut.png_text(bare), {})

    def test_person_poses_needs_its_packs_and_a_plain_model_name(self):
        class Yes:
            def available(self):
                return True

        class No:
            def available(self):
                return False

        image = {"filename": "x.png", "type": "output"}
        self.assertEqual(
            castcut.analyze_request({"op": "person-poses", "image": image}, None, Yes(), No()),
            {"op": "person-poses", "error": "no-person-read"},
        )
        for bad in ["segm/../../etc/x.pt", "segm/a/b.pt"]:
            with self.assertRaises(ValueError, msg=bad):
                castcut.analyze_request(
                    {"op": "person-poses", "image": image, "model": bad}, None, Yes(), Yes()
                )


    def test_duo_counts_needs_its_nodes_checks_models_and_counts(self):
        class Pose:
            def available(self):
                return True

            def openpose_json(self, rgb, hands, body, face):
                assert (hands, body, face) == (False, True, False)
                return "[]"

        class Reader:
            def __init__(self, ok=True):
                self.ok = ok
                self.asked = None

            def available(self):
                return self.ok

            def counts_available(self):
                return self.ok

            def counts(self, rgb, models, threshold):
                self.asked = (models, threshold)
                return {key: 2 for key in models}

        image = {"data": base64.b64encode(_png_bytes()).decode()}
        self.assertEqual(
            castcut.analyze_request({"op": "duo-counts", "image": image}, None, Pose(), Reader(False)),
            {"op": "duo-counts", "error": "no-duo-counts"},
        )
        reader = Reader()
        reply = castcut.analyze_request(
            {
                "op": "duo-counts",
                "image": image,
                "threshold": 0.5,
                "models": {
                    "faces": {"model": "bbox/face_yolov8m.pt", "segm": False},
                    "penises": {"model": "segm/nsfw-seg-penis-s.pt", "segm": True},
                },
            },
            None,
            Pose(),
            reader,
        )
        self.assertEqual(reply, {"op": "duo-counts", "counts": {"faces": 2, "penises": 2}, "openpose_json": "[]"})
        self.assertEqual(
            reader.asked,
            ({"faces": ("bbox/face_yolov8m.pt", False), "penises": ("segm/nsfw-seg-penis-s.pt", True)}, 0.5),
        )
        for models in ({"faces": {"model": "bbox/../x.pt"}}, {"elbows": {"model": "bbox/a.pt"}}, {"faces": {}}):
            with self.assertRaises(ValueError, msg=str(models)):
                castcut.analyze_request(
                    {"op": "duo-counts", "image": image, "models": models}, None, Pose(), Reader()
                )



class UsageSplit(unittest.TestCase):
    """1.12.0: usage splits wait (executor thread, analyzer lock) from work; builds and errors apart."""

    def setUp(self):
        castcut.USAGE.clear()

    def test_wait_work_builds_and_errors_are_apart(self):
        castcut.record_usage("analyze:pose", True, 300, wait_ms=100)
        castcut.record_usage("analyze:pose", True, 500, wait_ms=0)
        castcut.record_usage("analyze:pose", True, 2000, wait_ms=10, built=True)
        castcut.record_usage("analyze:pose", False, 40, wait_ms=5)
        castcut.record_usage("analyze:pose", True, 50, wait_ms=80)  # wait never above the whole
        pose = castcut.usage_payload()["routes"]["analyze:pose"]
        self.assertEqual(pose["served"], 4)
        self.assertEqual(pose["errors"], 1)
        self.assertEqual(pose["avgMs"], round((300 + 500 + 2000 + 40 + 50) / 5, 1))
        self.assertEqual(pose["split"], 3)
        self.assertEqual(pose["avgWaitMs"], round((100 + 0 + 50) / 3, 1))
        self.assertEqual(pose["avgWorkMs"], round((200 + 500 + 0) / 3, 1))
        self.assertEqual(pose["builds"], 1)
        self.assertEqual(pose["avgBuildMs"], 2000.0)
        self.assertEqual(pose["avgErrorMs"], 40.0)

    def test_timed_call_counts_lock_wait_and_model_builds(self):
        import threading  # noqa: PLC0415
        import time  # noqa: PLC0415

        lock = threading.Lock()
        stats = {}

        def work():
            with castcut.waited(lock):
                castcut.note_model_build()
                return "done"

        lock.acquire()
        result = []
        worker = threading.Thread(
            target=lambda: result.append(castcut.timed_call(stats, time.perf_counter(), work))
        )
        worker.start()
        time.sleep(0.08)
        lock.release()
        worker.join(5)
        self.assertEqual(result, ["done"])
        self.assertGreaterEqual(stats["waitMs"], 60)
        self.assertTrue(stats["built"])
        # Outside a timed call the helpers only lock.
        with castcut.waited(lock):
            castcut.note_model_build()
        self.assertFalse(lock.locked())

    def test_timed_call_keeps_its_stats_when_work_raises(self):
        import time  # noqa: PLC0415

        stats = {}

        def boom():
            raise ValueError("bad")

        with self.assertRaises(ValueError):
            castcut.timed_call(stats, time.perf_counter(), boom)
        self.assertIn("waitMs", stats)
        self.assertFalse(stats["built"])


class PoseOwnSessions(unittest.TestCase):
    """
    1.12.0: pose reads build their own CPU onnxruntime sessions; they never call
    DwposeDetector.from_pretrained, whose module-global model the queued DWPreprocessor shares.
    """

    def _stubs(self, session_fails=False):
        calls = {"from_pretrained": 0, "sessions": []}
        shared = object()

        package = types.ModuleType("aux_stub.dwpose")
        wholebody = types.ModuleType("aux_stub.dwpose.wholebody")

        class Wholebody:
            def __init__(self, det_model_path=None, pose_model_path=None):
                self.det_filename = det_model_path
                self.pose_filename = pose_model_path
                self.det = self.pose = None

        wholebody.Wholebody = Wholebody
        wholebody.guess_onnx_input_shape_dtype = lambda name: (
            ((288, 384) if "384" in name else (192, 256)),
            np.float32,
        )
        wholebody.get_ort_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]

        class DwposeDetector:
            def __init__(self, estimation):
                self.dw_pose_estimation = estimation

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                calls["from_pretrained"] += 1
                return cls(package.global_cached_dwpose)

            def __call__(self, image, **kwargs):
                return image, {"people": [], "canvas_width": 4, "canvas_height": 4}

        DwposeDetector.__module__ = "aux_stub.dwpose"
        package.DwposeDetector = DwposeDetector
        package.global_cached_dwpose = shared
        package.custom_hf_download = lambda repo, filename: f"/ckpts/{repo}/{filename}"

        wrapper = types.ModuleType("aux_stub_wrapper")
        wrapper.DwposeDetector = DwposeDetector
        wrapper.DWPOSE_MODEL_NAME = "yzd-v/DWPose"

        def common_annotator_call(run, tensor, **kwargs):
            run(np.zeros((4, 4, 3), dtype=np.uint8))

        wrapper.common_annotator_call = common_annotator_call

        class DWPreprocessor:
            pass

        DWPreprocessor.__module__ = "aux_stub_wrapper"
        nodes = types.ModuleType("nodes")
        nodes.NODE_CLASS_MAPPINGS = {"DWPreprocessor": DWPreprocessor}

        ort = types.ModuleType("onnxruntime")

        class SessionOptions:
            intra_op_num_threads = 0
            inter_op_num_threads = 0

        class InferenceSession:
            def __init__(self, path, options=None, providers=None):
                if session_fails:
                    raise RuntimeError("no session")
                calls["sessions"].append((path, options, providers))

        ort.SessionOptions = SessionOptions
        ort.InferenceSession = InferenceSession

        torch = types.ModuleType("torch")
        torch.device = lambda name: name

        modules = {
            "nodes": nodes,
            "onnxruntime": ort,
            "torch": torch,
            "aux_stub_wrapper": wrapper,
            "aux_stub.dwpose": package,
            "aux_stub.dwpose.wholebody": wholebody,
        }
        return calls, shared, package, wholebody, modules

    def test_own_cpu_sessions_not_the_shared_model(self):
        from unittest import mock  # noqa: PLC0415

        calls, shared, package, wholebody, modules = self._stubs()
        providers_before = wholebody.get_ort_providers
        with mock.patch.dict(sys.modules, modules):
            analyzer = castcut.PoseAnalyzer()
            with redirect_stdout(io.StringIO()):
                analyzer.openpose_json_tensor(object())
                analyzer.openpose_json_tensor(object())
        self.assertEqual(calls["from_pretrained"], 0)
        self.assertIs(package.global_cached_dwpose, shared)
        self.assertIs(wholebody.get_ort_providers, providers_before)
        self.assertEqual(
            [path for path, _, _ in calls["sessions"]],
            ["/ckpts/yzd-v/DWPose/yolox_l.onnx", "/ckpts/yzd-v/DWPose/dw-ll_ucoco_384.onnx"],
        )
        for _, options, providers in calls["sessions"]:
            self.assertEqual(providers, ["CPUExecutionProvider"])
            self.assertEqual(options.intra_op_num_threads, castcut.POSE_ORT_THREADS)
        model = analyzer._model.dw_pose_estimation
        self.assertIsNot(model, shared)
        self.assertEqual(model.det_filename, "yolox_l.onnx")
        self.assertEqual(model.pose_filename, "dw-ll_ucoco_384.onnx")
        self.assertEqual(model.pose_input_size, (288, 384))
        self.assertEqual(
            analyzer.status(),
            {"backend": "onnxruntime-cpu", "threads": castcut.POSE_ORT_THREADS,
             "fallbackReads": 0, "fallbackReason": None},
        )

    def test_falls_back_to_the_shared_model_and_says_so(self):
        from unittest import mock  # noqa: PLC0415

        calls, shared, _package, _wholebody, modules = self._stubs(session_fails=True)
        log = io.StringIO()
        with mock.patch.dict(sys.modules, modules):
            analyzer = castcut.PoseAnalyzer()
            with redirect_stdout(log):
                analyzer.openpose_json_tensor(object())
                analyzer.openpose_json_tensor(object())
            previous = castcut._POSE_ANALYZER
            castcut._POSE_ANALYZER = analyzer
            try:
                health = castcut.health_payload({"running": 0, "pending": 0})
            finally:
                castcut._POSE_ANALYZER = previous
        self.assertEqual(calls["from_pretrained"], 1)
        self.assertIs(analyzer._model.dw_pose_estimation, shared)
        self.assertIn("onnxruntime CPU sessions failed (RuntimeError: no session)", log.getvalue())
        self.assertEqual(
            health["poseBackend"],
            {"backend": "controlnet_aux", "threads": None, "fallbackReads": 2,
             "fallbackReason": "RuntimeError: no session"},
        )

    def test_health_before_any_pose_read(self):
        previous = castcut._POSE_ANALYZER
        castcut._POSE_ANALYZER = None
        try:
            health = castcut.health_payload({"running": 0, "pending": 0})
        finally:
            castcut._POSE_ANALYZER = previous
        self.assertEqual(health["poseBackend"]["backend"], None)
        self.assertEqual(health["poseBackend"]["fallbackReads"], 0)


class FaceReferenceCache(unittest.TestCase):
    """1.12.0: a reference on disk is embedded once per (provider, path, mtime, size), LRU of 32."""

    def setUp(self):
        from unittest import mock  # noqa: PLC0415

        self.root = tempfile.mkdtemp()
        patcher = mock.patch.object(
            castcut, "_ref_path", lambda ref: os.path.join(self.root, ref["filename"])
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.analyzer = castcut.FaceAnalyzer()
        self.embedded = []

        def embedding(rgb, provider="CPU"):
            self.embedded.append((int(rgb.sum()), provider))
            return np.array([float(len(self.embedded)), 0.0])

        self.analyzer.embedding = embedding

    def tearDown(self):
        import shutil  # noqa: PLC0415

        shutil.rmtree(self.root, ignore_errors=True)

    def _write(self, name, shade=0, size=8):
        from PIL import Image  # noqa: PLC0415

        path = os.path.join(self.root, name)
        Image.new("RGB", (size, size), (shade, shade, shade)).save(path)
        return {"filename": name, "type": "output"}

    def test_hit_after_miss_and_per_provider(self):
        ref = self._write("plate.png", 10)
        first = self.analyzer.reference_embedding(ref, "CPU")
        again = self.analyzer.reference_embedding(ref, "CPU")
        self.assertIs(again, first)
        self.assertEqual(len(self.embedded), 1)
        self.analyzer.reference_embedding(ref, "CUDA")
        self.assertEqual(len(self.embedded), 2)
        self.assertEqual(self.analyzer.reference_cache(), {"size": 2, "hits": 1, "misses": 2})

    def test_changed_file_is_embedded_again_and_replaces_its_entry(self):
        ref = self._write("plate.png", 10)
        self.analyzer.reference_embedding(ref)
        stat = os.stat(os.path.join(self.root, "plate.png"))
        self._write("plate.png", 200, size=16)  # new size
        os.utime(os.path.join(self.root, "plate.png"), ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        self.analyzer.reference_embedding(ref)
        self.assertEqual(len(self.embedded), 2)
        self.assertEqual(self.analyzer.reference_cache()["size"], 1)
        # Same size, only the mtime moved: embedded again too.
        os.utime(os.path.join(self.root, "plate.png"), ns=(stat.st_atime_ns, stat.st_mtime_ns + 2 * 10**9))
        self.analyzer.reference_embedding(ref)
        self.assertEqual(len(self.embedded), 3)

    def test_base64_reference_is_never_cached(self):
        ref = {"data": base64.b64encode(_png_bytes()).decode()}
        self.analyzer.reference_embedding(ref)
        self.analyzer.reference_embedding(ref)
        self.assertEqual(len(self.embedded), 2)
        self.assertEqual(self.analyzer.reference_cache(), {"size": 0, "hits": 0, "misses": 0})

    def test_lru_keeps_the_32_most_recent(self):
        refs = [self._write(f"p{index}.png", index) for index in range(castcut.FACE_REFERENCE_CACHE_SIZE + 1)]
        for ref in refs[:-1]:
            self.analyzer.reference_embedding(ref)
        self.analyzer.reference_embedding(refs[0])  # p0 is now the most recent
        self.analyzer.reference_embedding(refs[-1])  # evicts p1, the least recent
        self.assertEqual(self.analyzer.reference_cache()["size"], castcut.FACE_REFERENCE_CACHE_SIZE)
        count = len(self.embedded)
        self.analyzer.reference_embedding(refs[0])
        self.assertEqual(len(self.embedded), count)  # still kept
        self.analyzer.reference_embedding(refs[1])
        self.assertEqual(len(self.embedded), count + 1)  # was evicted

    def test_face_distance_uses_the_cache_and_stubs_still_work(self):
        ref = self._write("plate.png", 10)
        image = self._write("still.png", 20)
        body = {"op": "face-distance", "reference": ref, "images": [image]}
        castcut.analyze_request(body, self.analyzer)
        castcut.analyze_request(body, self.analyzer)
        self.assertEqual(len(self.embedded), 3)  # reference once, the still twice
        self.assertEqual(self.analyzer.reference_cache()["hits"], 1)

        class Plain:  # an analyzer without the cache
            def embedding(self, rgb, provider="CPU"):
                return np.array([1.0, 0.0])

        reply = castcut.analyze_request(body, Plain())
        self.assertEqual(reply["distances"], [0.0])

    def test_no_face_reference_is_kept_until_the_file_changes(self):
        ref = self._write("plate.png", 10)
        path = os.path.join(self.root, "plate.png")
        calls = []

        def no_face(rgb, provider="CPU"):
            calls.append(provider)
            return None

        self.analyzer.embedding = no_face
        self.assertIsNone(self.analyzer.reference_embedding(ref))
        self.assertIsNone(self.analyzer.reference_embedding(ref))
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.analyzer.reference_cache()["hits"], 1)
        stat = os.stat(path)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # the plate was fixed
        self.assertIsNone(self.analyzer.reference_embedding(ref))
        self.assertEqual(len(calls), 2)

    def test_file_changed_while_read_is_not_kept(self):
        ref = self._write("plate.png", 10)
        path = os.path.join(self.root, "plate.png")
        calls = []

        def touching(rgb, provider="CPU"):
            calls.append(provider)
            stat = os.stat(path)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9 * len(calls)))
            return np.array([1.0, 0.0])

        self.analyzer.embedding = touching
        self.analyzer.reference_embedding(ref)
        self.assertEqual(self.analyzer.reference_cache()["size"], 0)
        self.analyzer.reference_embedding(ref)
        self.assertEqual(len(calls), 2)  # the next call missed too
        self.assertEqual(self.analyzer.reference_cache()["hits"], 0)

    def test_health_reports_face_references(self):
        ref = self._write("plate.png", 10)
        self.analyzer.reference_embedding(ref)
        self.analyzer.reference_embedding(ref)
        previous = castcut._ANALYZER
        castcut._ANALYZER = self.analyzer
        try:
            health = castcut.health_payload({"running": 0, "pending": 0})
        finally:
            castcut._ANALYZER = previous
        self.assertEqual(health["faceReferences"], {"size": 1, "hits": 1, "misses": 1})
        castcut._ANALYZER = None
        try:
            empty = castcut.health_payload({"running": 0, "pending": 0})
        finally:
            castcut._ANALYZER = previous
        self.assertEqual(empty["faceReferences"], {"size": 0, "hits": 0, "misses": 0})

    def test_cache_stats_do_not_wait_for_a_face_read(self):
        ref = self._write("plate.png", 10)
        self.analyzer.reference_embedding(ref)
        done = threading.Event()
        result = {}

        def read_stats():
            result["stats"] = self.analyzer.reference_cache()
            result["hit"] = self.analyzer.reference_embedding(ref)
            done.set()

        with self.analyzer._lock:  # a face read is running
            worker = threading.Thread(target=read_stats)
            worker.start()
            self.assertTrue(done.wait(5))
        worker.join()
        self.assertEqual(result["stats"]["size"], 1)
        self.assertIsNotNone(result["hit"])

    def test_face_models_are_detection_and_recognition_only(self):
        from unittest import mock  # noqa: PLC0415

        made = []

        class FaceAnalysis:
            def __init__(self, **kwargs):
                made.append(kwargs)

            def prepare(self, ctx_id, det_size):
                pass

        app = types.ModuleType("insightface.app")
        app.FaceAnalysis = FaceAnalysis
        insightface = types.ModuleType("insightface")
        insightface.app = app
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.models_dir = "/models"
        stubs = {"insightface": insightface, "insightface.app": app, "folder_paths": folder_paths}
        with mock.patch.dict(sys.modules, stubs):
            castcut.FaceAnalyzer()._model("CPU")
        self.assertEqual(made[0]["allowed_modules"], ["detection", "recognition"])
        self.assertEqual(made[0]["name"], "buffalo_l")
        self.assertEqual(made[0]["providers"], ["CPUExecutionProvider"])


class EditorWorkflowTests(unittest.TestCase):
    """1.5.0: "Open in ComfyUI" writes the still's graph where the editor can open it by URL."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.saved = (castcut.PACK_DIR, castcut.EDITOR_WORKFLOWS_DIR, castcut.EDITOR_WORKFLOWS_AT_START)
        pack = os.path.join(self.tmp, "castcut-nodes")
        os.makedirs(os.path.join(pack, "example_workflows"))
        castcut.PACK_DIR = pack
        castcut.EDITOR_WORKFLOWS_DIR = os.path.join(pack, "example_workflows")
        castcut.EDITOR_WORKFLOWS_AT_START = True

    def tearDown(self):
        castcut.PACK_DIR, castcut.EDITOR_WORKFLOWS_DIR, castcut.EDITOR_WORKFLOWS_AT_START = self.saved

    def test_single_file_install_has_no_source(self):
        self.assertEqual(castcut.editor_workflow_request({"name": "x", "workflow": {"nodes": []}}),
                         {"source": None, "reason": "single-file"})

    def test_writes_template_and_keeps_newest(self):
        open(os.path.join(castcut.PACK_DIR, "__init__.py"), "w").close()
        result = castcut.editor_workflow_request({"name": "day-2026-10-07-ab12", "workflow": {"nodes": [1]}})
        self.assertEqual(result, {"source": "castcut-nodes", "template": "castcut-day-2026-10-07-ab12"})
        with open(os.path.join(castcut.EDITOR_WORKFLOWS_DIR, "castcut-day-2026-10-07-ab12.json")) as handle:
            self.assertEqual(json.load(handle), {"nodes": [1]})
        for index in range(castcut.EDITOR_WORKFLOW_KEEP + 3):
            castcut.editor_workflow_request({"name": f"n{index}", "workflow": {"nodes": []}})
        names = [n for n in os.listdir(castcut.EDITOR_WORKFLOWS_DIR) if n.startswith("castcut-")]
        self.assertEqual(len(names), castcut.EDITOR_WORKFLOW_KEEP)

    def test_rejects_bad_names_and_needs_a_restart_for_a_new_folder(self):
        open(os.path.join(castcut.PACK_DIR, "__init__.py"), "w").close()
        for bad in ["../x", "a b", ""]:
            with self.assertRaises(ValueError, msg=bad):
                castcut.editor_workflow_request({"name": bad, "workflow": {"nodes": []}})
        castcut.EDITOR_WORKFLOWS_AT_START = False
        self.assertEqual(castcut.editor_workflow_request({"name": "x", "workflow": {"nodes": []}})["reason"], "restart")


if __name__ == "__main__":
    unittest.main()


class Transcribe(unittest.TestCase):
    def _audio(self, amplitude, seconds=2.0, rate=24000):
        t = np.arange(int(seconds * rate)) / rate
        wave = (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        return {"waveform": wave.reshape(1, 1, -1), "sample_rate": rate}

    def test_silence_is_empty_without_whisper(self):
        called = []
        text = castcut.transcribe_audio(self._audio(1e-4), _pipeline=lambda *a, **k: called.append(1))
        self.assertEqual(text, "")
        self.assertEqual(called, [])

    def test_speech_goes_to_whisper_at_16k(self):
        seen = {}

        def fake(inputs, generate_kwargs=None):
            seen["rate"] = inputs["sampling_rate"]
            seen["len"] = len(inputs["raw"])
            seen["kwargs"] = generate_kwargs
            return {"text": "  Hi there.  "}

        text = castcut.transcribe_audio(self._audio(0.3), language="en", _pipeline=fake)
        self.assertEqual(text, "Hi there.")
        self.assertEqual(seen["rate"], 16000)
        self.assertEqual(seen["len"], 32000)
        # A 2 s clip: at most 24 + 2 x 8 tokens (#376).
        self.assertEqual(seen["kwargs"], {"language": "en", "task": "transcribe", "max_new_tokens": 40})

    def test_a_clip_over_30_s_is_heard_in_30_s_windows(self):
        seen = []

        def fake(inputs, generate_kwargs=None, **kw):
            seen.append((len(inputs["raw"]) / 16000, generate_kwargs["max_new_tokens"], kw))
            return {"text": "Hi there."}

        castcut.hear_audio(self._audio(0.3, seconds=38), _pipeline=fake)
        castcut.hear_audio(self._audio(0.3, seconds=30), _pipeline=fake)
        # Before, a clip over 30 s failed in Whisper ("requires return_timestamps"): heard as nothing.
        self.assertEqual(seen[0], (38.0, 264, {"chunk_length_s": 30}))
        self.assertEqual(seen[1], (30.0, 264, {}))
        # The cap on the whole text grows with the clip: 38 s of a loop still reads as garbled.
        self.assertEqual(castcut.transcript_unheard_reason("x", 24 + 38 * 8, tokens=24 + 38 * 8), "token-cap")

    def test_node_reports_the_text(self):
        node = castcut.CastcutTranscribe()
        castcut._TRANSCRIBERS["fake"] = lambda inputs, generate_kwargs=None: {"text": "Hello."}
        out = node.transcribe(self._audio(0.3), model="fake")
        self.assertEqual(out["ui"]["castcut_text"], ["Hello."])
        self.assertEqual(out["result"], ("Hello.",))
        self.assertNotIn("castcut_unheard", out["ui"])

    # #376: a Whisper stuck in a loop wrote "people people ..." for every clip, read as its words.

    def tearDown(self):
        castcut._TRANSCRIBERS.pop("fake", None)
        castcut._TORCH_FOR_TESTS = None
        castcut._TRANSCRIBER_FACTORY = None

    def test_a_loop_is_flagged_not_silent_and_keeps_its_text(self):
        people = " ".join(["people"] * 448)
        text, reason = castcut.hear_audio(self._audio(0.3), _pipeline=lambda *a, **k: {"text": people})
        self.assertEqual(text, people, "the text is kept: never '' (that reads as a silent clip)")
        self.assertIn(reason, ("repeated", "token-cap"))
        castcut._TRANSCRIBERS["fake"] = lambda inputs, generate_kwargs=None: {"text": people}
        castcut._TRANSCRIBER_FACTORY = lambda model: (lambda inputs, generate_kwargs=None: {"text": people})
        with redirect_stdout(io.StringIO()):
            out = castcut.CastcutTranscribe().transcribe(self._audio(0.3), model="fake")
        self.assertEqual(out["ui"]["castcut_text"], [people])
        self.assertIn(out["ui"]["castcut_unheard"][0], ("repeated", "token-cap"))

    def test_a_repeated_phrase_is_flagged(self):
        for said in [" ".join(["thank you so much"] * 20), " ".join(["I am here."] * 8), " ".join(["no"] * 12)]:
            self.assertEqual(castcut.transcript_unheard_reason(said), "repeated", said[:30])

    def test_real_lines_are_not_flagged(self):
        for said in [
            "I love you. I love you.",
            "Hahaha",
            "Heh, heh, heh.",
            "I honestly, uh...",
            " ".join(["no"] * 11),
            "You always say that, and every single time you say it I believe you again for a while.",
            "Come here. Come here. Come here, I said, and bring the keys with you when you do.",
            # A whole sentence said again and again is speech, not a loop (a 9-word line 8 times).
            " ".join(["Every morning I walk down to the water and wait."] * 8),
        ]:
            self.assertIsNone(castcut.transcript_unheard_reason(said), said)

    def test_reaching_the_token_cap_is_flagged(self):
        self.assertEqual(castcut.transcript_unheard_reason("a b c", max_tokens=40, tokens=40), "token-cap")
        self.assertIsNone(castcut.transcript_unheard_reason("a b c", max_tokens=40, tokens=12))
        self.assertEqual(castcut.transcribe_max_tokens(2), 40)
        self.assertEqual(castcut.transcribe_max_tokens(300), 264)

    def test_whisper_runs_with_a_float32_default_dtype_and_gives_it_back(self):
        state = {"dtype": "float16", "seen": []}
        fake_torch = types.SimpleNamespace(
            float32="float32",
            get_default_dtype=lambda: state["dtype"],
            set_default_dtype=lambda dtype: state.update(dtype=dtype),
        )
        castcut._TORCH_FOR_TESTS = fake_torch

        def factory(model):
            state["seen"].append(("load", state["dtype"]))

            def asr(inputs, generate_kwargs=None):
                state["seen"].append(("run", state["dtype"]))
                return {"text": "Hello."}

            return asr

        castcut._TRANSCRIBER_FACTORY = factory
        text, reason = castcut.hear_audio(self._audio(0.3), model="fake")
        self.assertEqual((text, reason), ("Hello.", None))
        self.assertEqual(state["seen"], [("load", "float32"), ("run", "float32")])
        self.assertEqual(state["dtype"], "float16", "another node's default is given back")

    def test_a_garbled_answer_reloads_whisper_once_and_says_so(self):
        people = " ".join(["people"] * 60)
        answers = [people, "Hello."]
        loads = []

        def factory(model):
            said = answers[len(loads)]
            loads.append(model)
            return lambda inputs, generate_kwargs=None: {"text": said}

        castcut._TRANSCRIBER_FACTORY = factory
        log = io.StringIO()
        with redirect_stdout(log):
            self.assertEqual(castcut.hear_audio(self._audio(0.3), model="fake"), ("Hello.", None))
        self.assertEqual(len(loads), 2)
        self.assertIn("garbled (repeated)", log.getvalue())
        # Garbled again after the reload: flagged, never a third load.
        castcut._TRANSCRIBERS.pop("fake", None)
        loads.clear()
        answers[:] = [people, people]
        with redirect_stdout(io.StringIO()):
            text, reason = castcut.hear_audio(self._audio(0.3), model="fake")
        self.assertEqual((text, reason), (people, "repeated"))
        self.assertEqual(len(loads), 2)


class StageTimerTests(unittest.TestCase):
    """ENGINE_PLAN.md phase 1: each node's start, first step and end, from ComfyUI's events."""

    def _timer(self):
        clock = {"now": 1000}
        timer = castcut.StageTimer(clock=lambda: clock["now"])
        return timer, clock

    def test_a_job_s_nodes_their_first_step_and_its_end(self):
        timer, clock = self._timer()
        steps = [
            ("execution_start", {"prompt_id": "p1"}, 1000),
            ("execution_cached", {"prompt_id": "p1", "nodes": ["1", 2]}, 1005),
            ("executing", {"prompt_id": "p1", "node": "3"}, 1010),
            ("executing", {"prompt_id": "p1", "node": "5"}, 1400),
            ("progress", {"prompt_id": "p1", "node": "5", "value": 1, "max": 8}, 4400),
            ("progress", {"prompt_id": "p1", "node": "5", "value": 2, "max": 8}, 4900),
            ("executing", {"prompt_id": "p1", "node": "8"}, 9400),
            ("executing", {"prompt_id": "p1", "node": None}, 9900),
            ("execution_success", {"prompt_id": "p1"}, 9910),
        ]
        for event, data, at in steps:
            clock["now"] = at
            timer.note(event, data)
        job = timer.timings("p1")
        self.assertEqual(job["started"], 1000)
        self.assertEqual(job["ended"], 9910)
        self.assertEqual(job["outcome"], "success")
        self.assertEqual(job["cached"], ["1", "2"])
        self.assertEqual(
            job["nodes"],
            [
                {"id": "3", "start": 1010, "firstStep": None, "end": 1400},
                {"id": "5", "start": 1400, "firstStep": 4400, "end": 9400},
                {"id": "8", "start": 9400, "firstStep": None, "end": 9900},
            ],
        )

    def test_unknown_jobs_other_events_and_the_cap(self):
        timer, _ = self._timer()
        self.assertIsNone(timer.timings("nope"))
        timer.note("status", {"exec_info": {}})  # no prompt_id: ignored
        timer.note("executing", "not a dict")
        self.assertEqual(castcut.timings_request({"prompt_id": "nope"}), {"promptId": "nope", "unknown": True})
        with self.assertRaises(ValueError):
            castcut.timings_request({})
        timer.MAX_JOBS = 3
        for n in range(5):
            timer.note("execution_start", {"prompt_id": f"j{n}"})
        self.assertIsNone(timer.timings("j0"))
        self.assertIsNotNone(timer.timings("j4"))

    def test_the_hook_passes_every_event_on_and_hooks_once(self):
        timer, _ = self._timer()
        sent = []

        class Server:
            def send_sync(self, event, data, sid=None):
                sent.append((event, sid))

        server = Server()
        self.assertTrue(castcut.hook_stage_timer(server, timer))
        self.assertFalse(castcut.hook_stage_timer(server, timer))
        server.send_sync("execution_start", {"prompt_id": "p9"}, "client-a")
        self.assertEqual(sent, [("execution_start", "client-a")])
        self.assertIsNotNone(timer.timings("p9"))


class EncodeQwenImage21Tests(unittest.TestCase):
    """ENGINE_PLAN.md phase 2: a cfg-1 encode reads the pictures once, not for the negative too."""

    class _Pixels:
        """Just enough of an image tensor: [1, h, w, c]."""

        def __init__(self, h, w, c=3, fill=0.5):
            self.shape = (1, h, w, c)
            self.fill = fill

        def __getitem__(self, key):
            return self

        def movedim(self, *_):
            return CastcutEncodeShim(self)

        def detach(self):
            return self

        def cpu(self):
            return self

        def contiguous(self):
            return self

        def numpy(self):
            return np.full((2, 2), self.fill, dtype=np.float32)

    def setUp(self):
        self.calls = []
        test = self

        class Clip:
            def tokenize(self, text, **kwargs):
                test.calls.append((text, len(kwargs.get("images") or [])))
                return text

            def encode_from_tokens_scheduled(self, tokens):
                return [[tokens, {}]]

        class Vae:
            encodes = 0

            def encode(self, pixels):
                Vae.encodes += 1
                return f"latent{Vae.encodes}"

        self.clip, self.vae = Clip(), Vae()
        stubs = {
            "torch": types.SimpleNamespace(zeros=lambda shape, device=None: ("zeros", tuple(shape))),
            "comfy": types.ModuleType("comfy"),
            "comfy.model_management": types.SimpleNamespace(intermediate_device=lambda: "cpu"),
            "comfy.utils": types.SimpleNamespace(common_upscale=lambda samples, w, h, *_: samples),
            "node_helpers": types.SimpleNamespace(
                conditioning_set_values=lambda cond, values, append=False: [[c[0], {**c[1], **values}] for c in cond]
            ),
        }
        stubs["comfy"].utils = stubs["comfy.utils"]
        stubs["comfy"].model_management = stubs["comfy.model_management"]
        self._saved = {name: sys.modules.get(name) for name in stubs}
        sys.modules.update(stubs)
        castcut._REF_LATENTS = None

    def tearDown(self):
        for name, module in self._saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    def test_resizes_like_the_core_node(self):
        self.assertEqual(castcut.qwen21_reference_size(1472, 1104, 1280), (1472, 1120))
        self.assertEqual(castcut.qwen21_reference_size(1104, 1472, 1280), (1120, 1472))
        self.assertEqual(castcut.qwen21_reference_size(1000, 1000, 0), (992, 992))

    def test_pictures_go_to_the_prompt_only_and_latents_are_reused(self):
        node = castcut.CastcutEncodeQwenImage21()
        plate, room = self._Pixels(1104, 1472, fill=0.1), self._Pixels(1104, 1472, fill=0.2)
        positive, negative, latent = node.encode(self.clip, "a prompt", 1280, self.vae, image_1=plate, image_3=room)
        self.assertEqual(self.calls, [("a prompt", 2), ("", 0)])
        self.assertEqual(positive[0][1]["reference_latents"], ["latent1", "latent2"])
        self.assertEqual(negative[0][1]["reference_latents"], ["latent1", "latent2"])
        self.assertEqual(latent["samples"], ("zeros", (1, 64, 1120 // 16, 1472 // 16)))
        # The next shot of the scene: the same plate is not encoded again.
        node.encode(self.clip, "next", 1280, self.vae, image_1=self._Pixels(1104, 1472, fill=0.1))
        self.assertEqual(self.vae.encodes, 2)


class CastcutEncodeShim:
    """The [1, c, h, w] view of a _Pixels (movedim), for the resize's shape reads."""

    def __init__(self, pixels):
        _, h, w, c = pixels.shape
        self.shape = (1, c, h, w)
        self.pixels = pixels

    def movedim(self, *_):
        return self.pixels
