from pathlib import Path

import pytest

from sapo_identification.data import validate_imagefolder


def test_validate_imagefolder_counts_individuals(tmp_path: Path) -> None:
    (tmp_path / "sapo_001").mkdir()
    (tmp_path / "sapo_002").mkdir()
    (tmp_path / "sapo_001" / "a.jpg").write_bytes(b"fake")
    (tmp_path / "sapo_001" / "b.png").write_bytes(b"fake")
    (tmp_path / "sapo_002" / "c.jpeg").write_bytes(b"fake")
    assert validate_imagefolder(tmp_path) == {"sapo_001": 2, "sapo_002": 1}


def test_validate_imagefolder_rejects_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Nenhuma imagem encontrada"):
        validate_imagefolder(tmp_path)
