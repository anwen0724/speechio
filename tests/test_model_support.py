"""Discover models by task without providing model files or knowing their IDs."""

from pathlib import Path
from typing import Any

import numpy as np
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


@pytest.mark.parametrize("size", [1, 2])
def test_model_id_type_checked_before_comparison(tmp_path: Path, size: int) -> None:
    bad: Any = np.array(["iic/SenseVoiceSmall"] * size)
    with pytest.raises(ConfigurationError):
        support(bad)
    config = LocalModel(bad, tmp_path)
    with pytest.raises(ConfigurationError):
        config.open()


@pytest.mark.parametrize("option", ["device", "directory"])
def test_invalid_config_never_opens_an_instance(tmp_path: Path, option: str) -> None:
    model_id = "OpenBMB/VoxCPM2"
    value = "cpu" if option == "device" else str(tmp_path)
    for bad in (np.array([value]), np.array([value, value]), [value], ""):
        settings: dict[str, Any] = {"directory": tmp_path, option: bad}
        config = LocalModel(model_id, **settings)
        with pytest.raises(ConfigurationError):
            config.open()
    with LocalModel(model_id, str(tmp_path), device="cpu").open() as instance:
        assert instance.device == "cpu" and instance.state == State.IDLE
