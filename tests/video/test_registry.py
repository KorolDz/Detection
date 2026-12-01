import unittest

from media_verify.video.core.config import DEFAULT_CONFIG_PATH, load_config
from media_verify.video.core.schemas import DetectorConfig
from media_verify.video.detectors.registry import build_detector, build_detectors


class ConfigTests(unittest.TestCase):
    def test_default_registry(self) -> None:
        config = load_config()
        ids = [detector.id for detector in config.detectors]
        # В реестре ровно 3 модели: 1 готовая HF + 2 свои (FF++ / FF++&Celeb-DF).
        self.assertEqual(
            set(ids),
            {"hf_celebd_vit", "own_effnet_b0_ffc", "own_effnet_ffpp"},
        )
        # Слабые/шумящие модели удалены из реестра (а не просто отключены):
        # own_effnet_celebdf (Acc ≈ 0.70), own_effnet_dfdc (AUC 0.51), hf_wvolf_vit (AUC 0.47).
        for removed in ("own_effnet_celebdf", "own_effnet_dfdc", "hf_wvolf_vit"):
            self.assertNotIn(removed, ids)
        # Все оставшиеся модели участвуют в голосовании.
        enabled_ids = {detector.id for detector in config.detectors if detector.enabled}
        self.assertEqual(enabled_ids, set(ids))
        self.assertEqual(config.fusion.method, "soft_voting")
        self.assertEqual(config.sampling.frames_per_video, 24)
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
