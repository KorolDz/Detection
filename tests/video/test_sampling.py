import unittest

from media_verify.video.pipeline.sampling import fps_interval_indices, select_indices, uniform_indices


class SamplingTests(unittest.TestCase):
    def test_uniform_count_and_bounds(self) -> None:
        indices = uniform_indices(1000, 10)
        self.assertEqual(len(indices), 10)
        self.assertTrue(all(0 <= index < 1000 for index in indices))
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(len(set(indices)), len(indices))

    def test_uniform_more_frames_than_video(self) -> None:
        self.assertEqual(uniform_indices(5, 20), [0, 1, 2, 3, 4])

    def test_uniform_single_frame(self) -> None:
        self.assertEqual(uniform_indices(10, 1), [5])

    def test_uniform_empty(self) -> None:
        self.assertEqual(uniform_indices(0, 10), [])
        self.assertEqual(uniform_indices(10, 0), [])

    def test_fps_interval(self) -> None:
        self.assertEqual(fps_interval_indices(100, 25, 1.0), [0, 25, 50, 75])

    def test_select_indices_fallback(self) -> None:
        self.assertEqual(select_indices(0, "fps_interval", 5, fps=25), [])
        self.assertEqual(len(select_indices(50, "fps_interval", 4, fps=25)), 2)


if __name__ == "__main__":
    unittest.main()
