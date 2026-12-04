import unittest

from media_verify.video.core.config import DEFAULT_CONFIG_PATH, load_config
from media_verify.video.core.schemas import DetectorConfig
from media_verify.video.detectors.registry import build_detector, build_detectors


class ConfigTests(unittest.TestCase):
    def test_default_registry(self) -> None:
        config = load_config()
        ids = ["hf_celebd_vit", "own_effnet_ffpp"]
        self.assertEqual([detector.id for detector in config.detectors], ids)
        self.assertEqual([detector.id for detector in build_detectors(config.detectors)], ids)
        self.assertEqual(config.fusion.method, "soft_voting")
        self.assertEqual(config.fusion.threshold, 0.5)
        self.assertEqual(config.fusion.weights, {"own_effnet_ffpp": 6.0, "hf_celebd_vit": 1.0})
        self.assertEqual(config.sampling.frames_per_video, 24)
        self.assertEqual(config.sampling.strategy, "uniform")
        self.assertEqual(config.face.detector, "mtcnn")
        self.assertTrue(DEFAULT_CONFIG_PATH.is_file())


class RegistryTests(unittest.TestCase):
    def test_build_hf_detector(self) -> None:
        detector = build_detector(
            DetectorConfig(
                id="x",
                name="x",
                type="hf_classifier",
                dataset="d",
                params={"model_id": "some/model"},
            )
        )
        self.assertEqual(detector.id, "x")
        self.assertEqual(detector.image_size, 224)

    def test_build_unknown_type(self) -> None:
        with self.assertRaises(ValueError):
            build_detector(DetectorConfig(id="x", name="x", type="bad", dataset="d"))

    def test_only_enabled(self) -> None:
        configs = [
            DetectorConfig(id="a", name="a", type="hf_classifier", dataset="d", enabled=True,
                           params={"model_id": "m"}),
            DetectorConfig(id="b", name="b", type="hf_classifier", dataset="d", enabled=False,
                           params={"model_id": "m"}),
        ]
        self.assertEqual([d.id for d in build_detectors(configs)], ["a"])
        self.assertEqual([d.id for d in build_detectors(configs, only_enabled=False)], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
