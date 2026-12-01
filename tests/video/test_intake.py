import tempfile
import unittest
from pathlib import Path

from media_verify.video.core.schemas import Modality
from media_verify.video.pipeline.intake import IntakeError, compute_sha256, detect_modality, intake


class IntakeTests(unittest.TestCase):
    def test_detect_video_case_insensitive(self) -> None:
        self.assertEqual(detect_modality("clip.MP4"), Modality.VIDEO)
        self.assertEqual(detect_modality("clip.avi"), Modality.VIDEO)
        self.assertEqual(detect_modality("clip.mov"), Modality.VIDEO)

    def test_detect_audio(self) -> None:
        self.assertEqual(detect_modality("voice.wav"), Modality.AUDIO)
        self.assertEqual(detect_modality("voice.mp3"), Modality.AUDIO)

    def test_detect_unknown_raises(self) -> None:
        with self.assertRaises(IntakeError):
            detect_modality("document.txt")

    def test_sha256_and_intake(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            path.write_bytes(b"hello world")
            self.assertEqual(len(compute_sha256(path)), 64)
            info = intake(path)
            self.assertEqual(info.modality, Modality.VIDEO)
            self.assertEqual(info.container, "mp4")
            self.assertEqual(info.size_bytes, 11)
            self.assertEqual(info.sha256, compute_sha256(path))

    def test_intake_missing_file(self) -> None:
        with self.assertRaises(IntakeError):
            intake("does-not-exist.mp4")


if __name__ == "__main__":
    unittest.main()
