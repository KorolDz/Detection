import math
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from media_verify.media import MediaError, NoAudioTrack, decode_media
from media_verify.pipeline import analyze_file, combine_with_video_result


class PipelineTests(unittest.TestCase):
    def test_decode_audio_and_video_with_same_interface(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            wav_path = folder / "voice.wav"
            samples = (0.2 * np.sin(2 * math.pi * 440 * np.arange(16000 * 5) / 16000) * 32767).astype("<i2")
            with wave.open(str(wav_path), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(16000)
                file.writeframes(samples.tobytes())
            with self.assertRaisesRegex(MediaError, "длиннее лимита"):
                decode_media(wav_path, max_seconds=1)
            video_path = folder / "voice.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1:d=5", "-i", str(wav_path), "-c:v", "mpeg4", "-c:a", "aac", str(video_path)], check=True)
            audio_result = decode_media(wav_path)
            video_result = decode_media(video_path)
            self.assertEqual(audio_result.source_kind, "audio")
            self.assertEqual(video_result.source_kind, "video")
            self.assertEqual(audio_result.sample_rate, video_result.sample_rate)
            self.assertAlmostEqual(audio_result.duration, video_result.duration, places=1)

    def test_video_without_audio_returns_readable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "silent.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1:d=1", "-c:v", "mpeg4", str(path)], check=True)
            with self.assertRaisesRegex(NoAudioTrack, "нет звуковой дорожки"):
                decode_media(path)

    def test_fusion_keeps_modalities_separate(self):
        result = combine_with_video_result({"verdict": "no_signs_found", "raw_score": 0.1}, {"verdict": "suspected_fake", "probability": 0.9})
        self.assertEqual(result["overall_verdict"], "suspected_fake")
        self.assertNotIn("probability", result)
        with self.assertRaisesRegex(ValueError, "разным файлам"):
            combine_with_video_result({"verdict": "no_signs_found", "sha256": "a"}, {"verdict": "no_signs_found", "sha256": "b"})
        with self.assertRaisesRegex(ValueError, "объектом JSON"):
            combine_with_video_result({"verdict": "no_signs_found"}, [])

    def test_removed_modes_return_readable_error(self):
        for mode in ("custom", "speech_xlsr", "unknown"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "speech_tf"):
                analyze_file("voice.wav", mode)


if __name__ == "__main__":
    unittest.main()

