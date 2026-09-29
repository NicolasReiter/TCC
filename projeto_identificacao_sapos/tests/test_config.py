from pathlib import Path

import pytest

from sapo_identification.config import load_config


def test_load_config_requires_sections(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("paths: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Seção obrigatória ausente"):
        load_config(config_file)


def test_load_config_returns_mapping(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "paths: {}\nimage: {}\ntraining: {}\n", encoding="utf-8"
    )
    assert set(load_config(config_file)) == {"paths", "image", "training"}
