from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, set_seed
from .inference import predict_image
from .training import train
from .data import convert_to_grayscale


def train_command() -> None:
    parser = argparse.ArgumentParser(description="Treina o identificador de sapos.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(int(config.get("seed", 42)))
    print(f"Checkpoint salvo em: {train(config)}")


def predict_command() -> None:
    parser = argparse.ArgumentParser(description="Identifica um sapo em uma imagem.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()
    result = predict_image(args.model, args.image, args.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))

def grayscale_command() -> None:
    parser = argparse.ArgumentParser(
        description="Converte as imagens para escala de cinza."
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    input_dir = Path(config["paths"]["raw_data_dir"])
    output_dir = Path(config["paths"]["interim_data_dir"])

    print(f"Imagens de entrada: {input_dir}")
    print(f"Imagens de saída: {output_dir}")
    print("Iniciando conversão para escala de cinza...")

    total = convert_to_grayscale(
        input_dir=input_dir,
        output_dir=output_dir,
    )

    print(f"Conversão concluída. {total} imagens processadas.")