from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from qwen_vl_utils import vision_process


class TestVideoReaderFallback(TestCase):
    def test_torchvision_failure_is_not_retried(self):
        element = {"video": "broken.mp4"}
        error = OSError("cannot decode video")
        reader = Mock(side_effect=error)

        with patch.object(vision_process, "get_video_reader_backend", return_value="torchvision"):
            with patch.dict(vision_process.VIDEO_READER_BACKENDS, torchvision=reader):
                with self.assertRaises(OSError) as raised:
                    vision_process.fetch_video(element)

        reader.assert_called_once_with(element)
        self.assertIs(raised.exception, error)

    def test_other_reader_can_still_fall_back_to_torchvision(self):
        element = {"video": "clip.mp4", "resized_height": 56, "resized_width": 56}
        frames = torch.zeros(2, 3, 56, 56, dtype=torch.uint8)
        metadata = {"fps": 24.0, "video_backend": "torchvision"}
        primary = Mock(side_effect=OSError("unsupported codec"))
        fallback = Mock(return_value=(frames, metadata, 2.0))

        with patch.object(vision_process, "get_video_reader_backend", return_value="decord"):
            with patch.dict(vision_process.VIDEO_READER_BACKENDS, decord=primary, torchvision=fallback):
                (video, info), fps = vision_process.fetch_video(
                    element, return_video_metadata=True, return_video_sample_fps=True
                )

        primary.assert_called_once_with(element)
        fallback.assert_called_once_with(element)
        self.assertTrue(torch.equal(video, frames.float()))
        self.assertEqual(info, metadata)
        self.assertEqual(fps, 2.0)
