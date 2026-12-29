"""Discover models by task without providing model files or knowing their IDs."""

from pathlib import Path

import pytest

from speechio import LocalModel, ModelSupport, State, list_models, support
from speechio.errors import ConfigurationError


def test_model_inventory_and_task_selection() -> None:
    models = list_models()
    assert isinstance(models, tuple)
    assert all(isinstance(info, ModelSupport) for info in models)
    assert sorted(info.model_id for info in models) == ["OpenBMB/VoxCPM2", "iic/SenseVoiceSmall"]
    assert [m.model_id for m in models if m.recognition is not None] == ["iic/SenseVoiceSmall"]
    assert [m.model_id for m in models if m.synthesis is not None] == ["OpenBMB/VoxCPM2"]
    assert [m.model_id for m in models if m.voice is not None] == ["OpenBMB/VoxCPM2"]


def test_discovered_models_match_lookup_and_open(tmp_path: Path) -> None:
    for info in list_models():
        assert support(info.model_id) == info
        with LocalModel(info.model_id, tmp_path).open() as instance:
            assert instance.capabilities == info
            assert instance.state == State.IDLE

    with pytest.raises(ConfigurationError):
        LocalModel("unknown", tmp_path).open()
