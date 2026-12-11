"""Exercise the custom detector, fit/evaluate flow and leakage checks."""

import csv
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from media_verify.config import SAMPLE_RATE
from media_verify.custom_augmentation import CODECS, perturb_channels, reencode_audio
from media_verify.custom_data import SPLITS, Recording, asvspoof_candidates, read_recordings, validate_recordings
from media_verify.custom_sources import read_ruasd_shard


class CustomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_channel_perturbation_is_repeatable_and_keeps_shape(self):
        signal = torch.sin(torch.arange(512) / 11).repeat(8, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            first = perturb_channels(signal)
            torch.manual_seed(42)
            second = perturb_channels(signal)
        self.assertEqual(first.shape, signal.shape)
        self.assertEqual(first.dtype, signal.dtype)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, signal))
        self.assertTrue(torch.isfinite(first).all())

    def test_codec_stress_case_keeps_duration_and_audible_signal(self):
        samples = (0.2 * np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(np.float32)
        for codec in CODECS:
            with self.subTest(codec=codec):
                result = reencode_audio(samples, codec)
                self.assertEqual(result.shape, samples.shape)
                self.assertEqual(result.dtype, samples.dtype)
                self.assertTrue(np.isfinite(result).all())
                self.assertGreater(float(np.std(result)), 0.05)

    def test_manifest_rejects_overlap_and_duplicates(self):
        original = Recording("first.npy", "speech_en", "real", "train", "actor", "dataset", "aa")
        same_speaker = Recording("second.npy", "speech_en", "fake", "test", "actor", "dataset", "bb")
        duplicate = Recording("other.npy", "speech_ru", "real", "test", "another", "dataset", "aa")
        with self.assertRaisesRegex(ValueError, "Группа пересекается"):
            validate_recordings([original, same_speaker])
        with self.assertRaisesRegex(ValueError, "Дубликат"):
            validate_recordings([original, duplicate])

    def test_reads_speech_from_a_historical_mixed_manifest(self):
        speeches = [Recording(f"{split}-{label}.npy", "speech_en", label, split,
                              f"actor-{split}", "dataset", f"{split}-{label}")
                    for split in SPLITS for label in ("real", "fake")]
        historical = Recording("old.npy", "other", "real", "train", "example", "history", "old")
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=vars(historical))
                writer.writeheader()
                writer.writerows(map(vars, [*speeches, historical]))
            self.assertEqual(read_recordings(manifest, domains=("speech_en",)), speeches)

    def test_asvspoof_keeps_official_splits(self):
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            for index, split in enumerate(("train", "dev", "eval")):
                identifier = f"LA_{split}_{index}"
                label = "bonafide" if index == 0 else "spoof"
                suffix = "trn" if split == "train" else "trl"
                archive.writestr(f"LA/ASVspoof2019.LA.cm.{split}.{suffix}.txt",
                                 f"LA_0{index} {identifier} - A01 {label}\n")
                archive.writestr(f"LA/ASVspoof2019_LA_{split}/flac/{identifier}.flac", b"fixture")
        with ZipFile(buffer) as archive:
            rows = asvspoof_candidates(archive)
        self.assertEqual([row.split for row in rows], list(SPLITS))
        self.assertEqual([row.label for row in rows], ["real", "fake", "fake"])

    def test_ruasd_reads_complete_records_from_truncated_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefix.tar"
            member = "raw_real_source_first"
            metadata = json.dumps({"group": "raw", "label": "real", "subset": "Source", "speakers": -1}).encode()
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as archive:
                for name, payload in [(member + ".wav", b"audio"), (member + ".json", metadata), ("partial.wav", b"x" * 300)]:
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    archive.addfile(info, io.BytesIO(payload))
            path.write_bytes(data.getvalue()[:2700])
            rows = read_ruasd_shard(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].group, "ruasd:real:source:unknown")
            self.assertEqual(path.read_bytes()[rows[0].offset:rows[0].offset + rows[0].size], b"audio")

if __name__ == "__main__":
    unittest.main()
