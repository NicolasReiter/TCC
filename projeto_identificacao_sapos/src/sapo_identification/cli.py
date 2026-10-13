from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, set_seed
from .inference import predict_image
from .preprocessing import (
    convert_to_grayscale,
    crop_frog_body,
    identify_abdomen_border,
)
from .training import train


def train_command() -> None:
    parser = argparse.ArgumentParser(
        description="Treina o identificador de sapos."
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    set_seed(
        int(config.get("seed", 42))
    )

    checkpoint = train(config)

    print(
        f"Checkpoint salvo em: {checkpoint}"
    )


def predict_command() -> None:
    parser = argparse.ArgumentParser(
        description="Identifica um sapo em uma imagem."
    )

    parser.add_argument(
        "--model",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--image",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.70,
    )

    args = parser.parse_args()

    result = predict_image(
        args.model,
        args.image,
        args.threshold,
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


def crop_command() -> None:
    parser = argparse.ArgumentParser(
        description="Recorta automaticamente o corpo dos sapos."
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    input_dir = Path(
        config["paths"]["raw_data_dir"]
    )

    output_dir = Path(
        config["paths"]["cropped_data_dir"]
    )

    crop_config = (
        config
        .get("preprocessing", {})
        .get("crop", {})
    )

    padding = float(
        crop_config.get(
            "padding",
            0.15,
        )
    )

    min_area_ratio = float(
        crop_config.get(
            "min_area_ratio",
            0.01,
        )
    )

    print(
        f"Imagens de entrada: {input_dir}"
    )

    print(
        f"Imagens de saída: {output_dir}"
    )

    print(
        "Iniciando recorte automático dos sapos..."
    )

    processed, failed = crop_frog_body(
        input_dir=input_dir,
        output_dir=output_dir,
        padding=padding,
        min_area_ratio=min_area_ratio,
    )

    print(
        f"Recorte concluído. "
        f"{processed} imagens processadas."
    )

    if failed:
        print(
            f"{failed} imagens não puderam ser processadas."
        )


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

    input_dir = Path(
        config["paths"]["cropped_data_dir"]
    )

    output_dir = Path(
        config["paths"]["grayscale_data_dir"]
    )

    print(
        f"Imagens de entrada: {input_dir}"
    )

    print(
        f"Imagens de saída: {output_dir}"
    )

    print(
        "Iniciando conversão para escala de cinza..."
    )

    total = convert_to_grayscale(
        input_dir=input_dir,
        output_dir=output_dir,
    )

    print(
        f"Conversão concluída. "
        f"{total} imagens processadas."
    )

def abdomen_command() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Identifica a borda da região abdominal dos sapos."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    input_dir = Path(
        config["paths"]["cropped_data_dir"]
    )

    border_dir = Path(
        config["paths"]["abdomen_border_dir"]
    )

    mask_dir = Path(
        config["paths"]["abdomen_mask_dir"]
    )

    abdomen_config = (
        config
        .get("preprocessing", {})
        .get("abdomen", {})
    )

    print(
        f"Imagens de entrada: {input_dir}"
    )

    print(
        f"Bordas do abdômen: {border_dir}"
    )

    print(
        f"Máscaras do abdômen: {mask_dir}"
    )

    print(
        "Iniciando identificação da região abdominal..."
    )

    processed, failed = identify_abdomen_border(
    input_dir=input_dir,
    border_dir=border_dir,
    mask_dir=mask_dir,

    blue_h_min=int(
        abdomen_config.get(
            "blue_h_min",
            85,
        )
    ),

    blue_h_max=int(
        abdomen_config.get(
            "blue_h_max",
            135,
        )
    ),

    saturation_min=int(
        abdomen_config.get(
            "saturation_min",
            45,
        )
    ),

    light_value_max=int(
        abdomen_config.get(
            "light_value_max",
            185,
        )
    ),

    top_ratio=float(
        abdomen_config.get(
            "top_ratio",
            0.18,
        )
    ),

    bottom_ratio=float(
        abdomen_config.get(
            "bottom_ratio",
            0.86,
        )
    ),

    center_search_ratio=float(
        abdomen_config.get(
            "center_search_ratio",
            0.18,
        )
    ),

    width_scale=float(
        abdomen_config.get(
            "width_scale",
            1.25,
        )
    ),

    min_radius_factor=float(
        abdomen_config.get(
            "min_radius_factor",
            0.70,
        )
    ),

    max_radius_factor=float(
        abdomen_config.get(
            "max_radius_factor",
            1.45,
        )
    ),

    smooth_window=int(
        abdomen_config.get(
            "smooth_window",
            21,
        )
    ),

    taper_start=float(
    abdomen_config.get(
        "taper_start",
        0.68,
        )
    ),

    taper_strength=float(
        abdomen_config.get(
            "taper_strength",
            0.28,
        )
    ),

    max_side_step_ratio=float(
    abdomen_config.get(
        "max_side_step_ratio",
        0.015,
    )
),
)

    print(
        f"Identificação concluída. "
        f"{processed} imagens processadas."
    )

    if failed:
        print(
            f"{failed} imagens não puderam ser processadas."
        )