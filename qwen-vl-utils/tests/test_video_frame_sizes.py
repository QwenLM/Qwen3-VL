"""CPU-only frame-list validation tests; no model weights or video files needed."""
import unittest

import torch
from PIL import Image

from qwen_vl_utils import fetch_video


class VideoFrameSizesTest(unittest.TestCase):
    def test_empty_list_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "frame list must not be empty"):
            fetch_video({"video": []})

    def test_mixed_sizes_identify_frames_and_resize_options(self):
        frames = [Image.new("RGB", (112, 112)), Image.new("RGB", (224, 224))]
        with self.assertRaisesRegex(
            ValueError,
            r"frame 0 has size \(112, 112\), but frame 1 has size \(224, 224\).*"
            r"resized_height and resized_width",
        ):
            fetch_video({"video": frames})

    def test_explicit_size_accepts_mixed_frames(self):
        frames = [Image.new("RGB", (112, 112)), Image.new("RGB", (224, 224))]
        video = fetch_video({"video": frames, "resized_height": 112, "resized_width": 112})
        self.assertEqual(tuple(video.shape), (2, 3, 112, 112))
        self.assertEqual(video.dtype, torch.float32)

    def test_equal_frames_preserve_padding_and_metadata(self):
        frames = [Image.new("RGB", (112, 112), color=(i * 40, 0, 0)) for i in range(3)]
        (video, metadata), fps = fetch_video(
            {"video": frames, "resized_height": 112, "resized_width": 112},
            return_video_sample_fps=True,
            return_video_metadata=True,
        )
        self.assertEqual(tuple(video.shape), (4, 3, 112, 112))
        torch.testing.assert_close(video[2], video[3])
        self.assertEqual(metadata["frames_indices"], [0, 1, 2, 3])
        self.assertEqual(fps, 2.0)


if __name__ == "__main__":
    unittest.main()
