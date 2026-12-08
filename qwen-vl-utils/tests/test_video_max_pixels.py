import pytest
from PIL import Image

from qwen_vl_utils.vision_process import VIDEO_MIN_TOKEN_NUM, fetch_video, process_vision_info


def _frames(n=4, size=(640, 480)):
    return [Image.new("RGB", size, (i * 40, 0, 0)) for i in range(n)]


@pytest.mark.parametrize("patch_size", [14, 16])
def test_max_pixels_below_default_video_min_pixels(patch_size):
    factor = patch_size * 2
    max_pixels = 64 * factor * factor
    assert max_pixels < VIDEO_MIN_TOKEN_NUM * factor * factor

    video = fetch_video({"video": _frames(), "max_pixels": max_pixels}, image_patch_size=patch_size)

    _, _, height, width = video.shape
    assert height % factor == 0 and width % factor == 0
    assert height * width <= max_pixels


def test_process_vision_info_with_small_video_max_pixels():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": _frames(), "sample_fps": 2.0, "max_pixels": 48 * 32 * 32},
                {"type": "text", "text": "Describe this video."},
            ],
        }
    ]
    _, videos = process_vision_info(messages, image_patch_size=16)
    assert videos[0].shape[-2] * videos[0].shape[-1] <= 48 * 32 * 32


def test_explicit_min_pixels_conflict_still_raises():
    # An explicit, contradictory min/max pair is still reported to the caller.
    with pytest.raises(AssertionError):
        fetch_video(
            {"video": _frames(), "min_pixels": 256 * 32 * 32, "max_pixels": 64 * 32 * 32},
            image_patch_size=16,
        )


def test_default_bounds_unchanged():
    video = fetch_video({"video": _frames()}, image_patch_size=16)
    _, _, height, width = video.shape
    assert height * width >= VIDEO_MIN_TOKEN_NUM * 32 * 32
