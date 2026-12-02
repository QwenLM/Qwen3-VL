import numpy as np
import pytest

from qwen_vl_utils.vision_process import calculate_video_frame_range


NTSC_FPS = 24000 / 1001


@pytest.mark.parametrize(
    ("start", "end", "fps", "expected"),
    [
        (0.07, 0.29, 100.0, (7, 29, 23)),
        (0.07, 0.08, 100.0, (7, 8, 2)),
        (0.071, 0.289, 100.0, (8, 28, 21)),
        (np.nextafter(0.35, np.inf), np.nextafter(0.40, -np.inf), 100.0, (36, 39, 4)),
        (25 / NTSC_FPS, 27 / NTSC_FPS, NTSC_FPS, (25, 27, 3)),
        (None, 0.29, 100.0, (0, 29, 30)),
        (0.07, None, 100.0, (7, 99, 93)),
        (-1.0, 2.0, 100.0, (0, 99, 100)),
        (None, None, 100.0, (0, 99, 100)),
    ],
)
def test_video_frame_range_uses_inclusive_timestamps(start, end, fps, expected):
    assert calculate_video_frame_range({"video_start": start, "video_end": end}, 100, fps) == expected
