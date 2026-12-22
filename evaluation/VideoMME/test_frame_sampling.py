import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from dataset_utils import extract_video_frames_with_timestamps


class SubtitleFrameSamplingTest(unittest.TestCase):
    def sample(self, frames, video_fps, **options):
        decord = MagicMock()
        reader = decord.VideoReader.return_value
        reader.__len__.return_value = frames
        reader.get_avg_fps.return_value = video_fps
        reader.get_frame_timestamp.side_effect = lambda indices: np.array(indices)[:, None] / video_fps
        with patch.dict(sys.modules, {"decord": decord}):
            return extract_video_frames_with_timestamps("clip.mp4", **options)

    def test_fractional_duration_matches_video_sampling(self):
        indices, timestamps = self.sample(36, 10, fps=2)
        self.assertEqual(indices, [0, 7, 14, 21, 28, 35])
        self.assertEqual(timestamps, [0, 0.7, 1.4, 2.1, 2.8, 3.5])

    def test_odd_max_frames_respects_frame_factor(self):
        indices, _ = self.sample(100, 10, fps=2, max_frames=5)
        self.assertEqual(indices, [0, 33, 66, 99])
