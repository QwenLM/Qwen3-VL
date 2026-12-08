import pytest

from qwen_vl_utils.vision_process import FRAME_FACTOR, smart_nframes


@pytest.mark.parametrize("total_frames", [3, 7, 11, 15, 31])
def test_nframes_equal_to_odd_total_frames_is_accepted(total_frames):
    # Asking for every frame of a clip with an odd frame count must not fail
    # just because rounding to FRAME_FACTOR goes past the end of the clip.
    nframes = smart_nframes({"nframes": total_frames}, total_frames=total_frames, video_fps=30.0)
    assert nframes % FRAME_FACTOR == 0
    assert FRAME_FACTOR <= nframes <= total_frames
    assert nframes == total_frames - 1


def test_nframes_capped_to_clip_length_does_not_fail():
    # The documented workaround for short clips: nframes = min(total_frames, 32).
    total_frames = 23
    nframes = smart_nframes({"nframes": min(total_frames, 32)}, total_frames=total_frames, video_fps=30.0)
    assert nframes == 22


def test_nframes_rounding_unchanged_when_it_fits():
    assert smart_nframes({"nframes": 7}, total_frames=100, video_fps=30.0) == 8
    assert smart_nframes({"nframes": 5}, total_frames=5, video_fps=30.0) == 4
    assert smart_nframes({"nframes": 32}, total_frames=32, video_fps=30.0) == 32


def test_nframes_larger_than_clip_still_raises():
    with pytest.raises(ValueError):
        smart_nframes({"nframes": 32}, total_frames=20, video_fps=30.0)
