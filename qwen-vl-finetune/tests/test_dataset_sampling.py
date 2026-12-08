import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qwenvl.data as data_registry  # noqa: E402
from qwenvl.data import data_processor  # noqa: E402
from qwenvl.train.argument import DataArguments  # noqa: E402


def _fake_processor():
    image_processor = SimpleNamespace(
        min_pixels=0, max_pixels=0, size={"shortest_edge": 0, "longest_edge": 0}, merge_size=2
    )
    return SimpleNamespace(image_processor=image_processor, video_processor=None, tokenizer=None)


def _build_dataset(tmp_path, monkeypatch, rank_seed, dataset_use="toy%30"):
    annotation_path = tmp_path / "toy.json"
    if not annotation_path.exists():
        annotations = [
            {"id": i, "conversations": [{"from": "human", "value": f"q{i}"}, {"from": "gpt", "value": f"a{i}"}]}
            for i in range(100)
        ]
        annotation_path.write_text(json.dumps(annotations))
    monkeypatch.setitem(
        data_registry.data_dict, "toy", {"annotation_path": str(annotation_path), "data_path": str(tmp_path)}
    )
    data_args = DataArguments(dataset_use=dataset_use)
    data_args.model_type = "qwen3vl"
    # Each distributed rank starts with its own global random state.
    random.seed(rank_seed)
    return data_processor.LazySupervisedDataset(_fake_processor(), data_args)


def test_sampled_subset_is_identical_across_ranks(tmp_path, monkeypatch):
    rank0 = _build_dataset(tmp_path, monkeypatch, rank_seed=0)
    rank1 = _build_dataset(tmp_path, monkeypatch, rank_seed=1)

    ids0 = [sample["id"] for sample in rank0.list_data_dict]
    ids1 = [sample["id"] for sample in rank1.list_data_dict]
    assert len(ids0) == 30
    assert ids0 == ids1


def test_sampling_does_not_consume_global_random_state(tmp_path, monkeypatch):
    _build_dataset(tmp_path, monkeypatch, rank_seed=123)
    after_sampling = random.random()
    random.seed(123)
    assert after_sampling == random.random()


def test_sampling_seed_selects_different_subsets():
    annotations = list(range(100))
    a = data_processor.sample_annotations(annotations, 0.3, seed=1)
    b = data_processor.sample_annotations(annotations, 0.3, seed=2)
    assert len(a) == len(b) == 30
    assert a != b
    assert a == data_processor.sample_annotations(annotations, 0.3, seed=1)
