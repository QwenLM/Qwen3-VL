from dataset_utils import load_subtitles


def test_frames_on_cue_boundaries_use_the_new_subtitle(tmp_path):
    path = tmp_path / "clip.srt"
    path.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nfirst\n\n"
        "2\n00:00:01,000 --> 00:00:02,000\nsecond\n",
        encoding="utf-8",
    )
    assert load_subtitles(str(path), [0.0]) == "first"
    assert load_subtitles(str(path), [1.0]) == "second"
    assert load_subtitles(str(path), [2.0]) == ""
    assert load_subtitles(str(path), [0.0, 0.5, 1.0]) == "first second"
