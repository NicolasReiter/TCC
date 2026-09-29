from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Carrega uma configuração YAML e valida sua estrutura mínima."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError("A configuração deve conter um objeto YAML no nível raiz.")
    for section in ("paths", "image", "training"):
        if section not in config:
            raise ValueError(f"Seção obrigatória ausente: {section}")
    return config


def set_seed(seed: int) -> None:
    """Define sementes para resultados reproduzíveis onde possível."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
