import unittest

from media_verify.video.core.schemas import DetectorScore
from media_verify.video.fusion.voting import fuse, hard_vote, weighted_soft_vote


def make_score(detector_id: str, prob, available: bool = True, error=None) -> DetectorScore:
    return DetectorScore(
        detector_id=detector_id,
        detector_name=detector_id,
        dataset="test",
        available=available,
        prob_fake=prob,
        frames_scored=1,
        error=error,
    )


class FusionTests(unittest.TestCase):
    def test_weighted_soft_vote_plain(self) -> None:
        scores = [make_score("a", 0.8), make_score("b", 0.4)]
        self.assertAlmostEqual(weighted_soft_vote(scores), 0.6, places=6)

    def test_weighted_soft_vote_with_weights(self) -> None:
        scores = [make_score("a", 0.8), make_score("b", 0.4)]
        self.assertAlmostEqual(weighted_soft_vote(scores, {"a": 3.0, "b": 1.0}), 0.7, places=6)

    def test_unavailable_ignored(self) -> None:
        scores = [make_score("a", 0.9), make_score("b", None, available=False, error="нет весов")]
        self.assertAlmostEqual(weighted_soft_vote(scores), 0.9, places=6)

    def test_verdict_manipulated(self) -> None:
        result = fuse([make_score("a", 0.9), make_score("b", 0.8)], threshold=0.5)
        self.assertEqual(result.verdict.value, "manipulated")
        self.assertAlmostEqual(result.prob_fake, 0.85, places=4)
        self.assertEqual(result.method, "soft_voting")

    def test_verdict_original_confidence(self) -> None:
        result = fuse([make_score("a", 0.1)], threshold=0.5)
        self.assertEqual(result.verdict.value, "original")
        self.assertAlmostEqual(result.confidence, 0.9, places=4)

    def test_unknown_when_no_scores(self) -> None:
        result = fuse([make_score("a", None, available=False, error="нет")], threshold=0.5)
        self.assertEqual(result.verdict.value, "unknown")
        self.assertEqual(result.confidence, 0.0)

    def test_hard_voting(self) -> None:
        scores = [make_score("a", 0.9), make_score("b", 0.8), make_score("c", 0.1)]
        result = fuse(scores, method="hard_voting", threshold=0.5)
        self.assertEqual(result.method, "hard_voting")
        self.assertAlmostEqual(result.prob_fake, 2 / 3, places=4)
        self.assertAlmostEqual(hard_vote(scores, 0.5), 2 / 3, places=6)

    def test_stacking_fallback_without_meta(self) -> None:
        result = fuse([make_score("a", 0.7)], method="stacking", threshold=0.5)
        self.assertEqual(result.method, "soft_voting")
        self.assertAlmostEqual(result.prob_fake, 0.7, places=4)

    def test_stacking_with_meta_model(self) -> None:
        class Meta:
            def predict_proba(self, features):
                return [[0.2, 0.8]]

        scores = [make_score("a", 0.9), make_score("b", 0.1)]
        result = fuse(
            scores,
            method="stacking",
            threshold=0.5,
            meta={"model": Meta(), "feature_ids": ["a", "b"]},
        )
        self.assertEqual(result.method, "stacking")
        self.assertAlmostEqual(result.prob_fake, 0.8, places=4)
        self.assertEqual(result.verdict.value, "manipulated")

    def test_stacking_missing_feature_falls_back(self) -> None:
        class Meta:
            def predict_proba(self, features):  # pragma: no cover - не вызывается
                return [[0.5, 0.5]]

        scores = [make_score("a", 0.9)]
        result = fuse(
            scores,
            method="stacking",
            threshold=0.5,
            meta={"model": Meta(), "feature_ids": ["a", "b"]},
        )
        self.assertEqual(result.method, "soft_voting")


if __name__ == "__main__":
    unittest.main()
