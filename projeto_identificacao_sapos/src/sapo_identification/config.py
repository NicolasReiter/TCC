from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(
    path: str | Path,
) -> dict[str, Any]:
    config_path = Path(path)

    with config_path.open(
        encoding="utf-8"
    ) as file:
        config = (
            yaml.safe_load(file)
            or {}
        )

    if not isinstance(
        config,
        dict,
    ):
        raise ValueError(
            "A configuração deve conter "
            "um objeto YAML no nível raiz."
        )

    if "paths" not in config:
        raise ValueError(
            "Seção obrigatória ausente: "
            "paths"
        )

    return config