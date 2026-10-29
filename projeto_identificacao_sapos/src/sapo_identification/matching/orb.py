from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ..data import list_images


def _extract_identity(
    image_path: Path,
) -> tuple[str, str]:
    """Obtém o indivíduo e a transformação pelo nome da imagem."""

    parts = image_path.stem.split("__", 1)

    individual_id = parts[0].upper()
    transformation = (
        parts[1]
        if len(parts) > 1
        else "original"
    )

    return individual_id, transformation


def _extract_features(
    image_path: Path,
    orb: cv2.ORB,
    foreground_threshold: int,
    mask_erode_kernel: int,
) -> tuple[list, np.ndarray | None]:
    """Extrai keypoints e descritores ORB da região válida da ROI."""

    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise ValueError(
            f"Não foi possível abrir {image_path}"
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    foreground = (
        np.max(image, axis=2)
        > foreground_threshold
    ).astype(np.uint8) * 255

    if mask_erode_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (
                mask_erode_kernel,
                mask_erode_kernel,
            ),
        )

        foreground = cv2.erode(
            foreground,
            kernel,
        )

    return orb.detectAndCompute(
        gray,
        foreground,
    )


def _compare(
    query_descriptors: np.ndarray | None,
    gallery_descriptors: np.ndarray | None,
    matcher: cv2.BFMatcher,
    ratio_threshold: float,
) -> dict[str, float | int]:
    """Compara dois conjuntos de descritores ORB."""

    if (
        query_descriptors is None
        or gallery_descriptors is None
        or len(query_descriptors) < 2
        or len(gallery_descriptors) < 2
    ):
        return {
            "score": 0.0,
            "good_matches": 0,
            "mean_distance": 256.0,
        }

    matches = matcher.knnMatch(
        query_descriptors,
        gallery_descriptors,
        k=2,
    )

    good_matches = []

    for pair in matches:
        if len(pair) < 2:
            continue

        first, second = pair

        if (
            first.distance
            < ratio_threshold
            * second.distance
        ):
            good_matches.append(first)

    if not good_matches:
        return {
            "score": 0.0,
            "good_matches": 0,
            "mean_distance": 256.0,
        }

    score = (
        len(good_matches)
        / len(query_descriptors)
    )

    mean_distance = float(
        np.mean(
            [
                match.distance
                for match in good_matches
            ]
        )
    )

    return {
        "score": float(score),
        "good_matches": len(good_matches),
        "mean_distance": mean_distance,
    }


def run_orb_experiment(
    gallery_dir: str | Path,
    queries_dir: str | Path,
    reports_dir: str | Path,
    nfeatures: int = 2000,
    ratio_threshold: float = 0.75,
    foreground_threshold: int = 5,
    mask_erode_kernel: int = 5,
) -> dict:
    """Executa identificação one-shot usando ORB e BFMatcher."""

    gallery_root = Path(gallery_dir)
    queries_root = Path(queries_dir)
    report_root = Path(reports_dir)

    gallery_images = list_images(
        gallery_root
    )

    query_images = [
        path
        for path in list_images(
            queries_root
        )
        if "__" in path.stem
    ]

    if not gallery_images:
        raise ValueError(
            "Nenhuma imagem encontrada na galeria."
        )

    if not query_images:
        raise ValueError(
            "Nenhuma query sintética encontrada."
        )

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    orb = cv2.ORB_create(
        nfeatures=nfeatures,
    )

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=False,
    )

    gallery_features = {}

    for image_path in gallery_images:
        individual_id = (
            image_path.stem.upper()
        )

        if individual_id in gallery_features:
            raise ValueError(
                f"Indivíduo duplicado na galeria: "
                f"{individual_id}"
            )

        keypoints, descriptors = (
            _extract_features(
                image_path,
                orb,
                foreground_threshold,
                mask_erode_kernel,
            )
        )

        gallery_features[
            individual_id
        ] = {
            "path": image_path,
            "keypoints": len(keypoints),
            "descriptors": descriptors,
        }

    ranking_rows = []
    predictions = []

    top1_correct = 0
    top3_correct = 0
    failed_queries = 0

    transformation_results = {}

    for query_path in query_images:
        expected_id, transformation = (
            _extract_identity(
                query_path
            )
        )

        if expected_id not in gallery_features:
            print(
                f"Referência não encontrada para: "
                f"{query_path.name}"
            )

            failed_queries += 1
            continue

        try:
            query_keypoints, query_descriptors = (
                _extract_features(
                    query_path,
                    orb,
                    foreground_threshold,
                    mask_erode_kernel,
                )
            )
        except ValueError as error:
            print(error)
            failed_queries += 1
            continue

        rankings = []

        for (
            candidate_id,
            gallery_data,
        ) in gallery_features.items():
            comparison = _compare(
                query_descriptors,
                gallery_data[
                    "descriptors"
                ],
                matcher,
                ratio_threshold,
            )

            rankings.append(
                {
                    "candidate_id": candidate_id,
                    "score": comparison["score"],
                    "good_matches": (
                        comparison[
                            "good_matches"
                        ]
                    ),
                    "mean_distance": (
                        comparison[
                            "mean_distance"
                        ]
                    ),
                    "gallery_keypoints": (
                        gallery_data[
                            "keypoints"
                        ]
                    ),
                }
            )

        rankings.sort(
            key=lambda item: (
                -item["score"],
                -item["good_matches"],
                item["mean_distance"],
            )
        )

        for rank, result in enumerate(
            rankings,
            start=1,
        ):
            ranking_rows.append(
                {
                    "query": query_path.name,
                    "expected_id": expected_id,
                    "transformation": transformation,
                    "rank": rank,
                    **result,
                }
            )

        predicted_top1 = (
            rankings[0][
                "candidate_id"
            ]
        )

        top3 = [
            result["candidate_id"]
            for result in rankings[:3]
        ]

        correct_top1 = (
            predicted_top1
            == expected_id
        )

        correct_top3 = (
            expected_id in top3
        )

        top1_correct += int(
            correct_top1
        )

        top3_correct += int(
            correct_top3
        )

        transformation_data = (
            transformation_results.setdefault(
                transformation,
                {
                    "total": 0,
                    "top1_correct": 0,
                    "top3_correct": 0,
                },
            )
        )

        transformation_data["total"] += 1

        transformation_data[
            "top1_correct"
        ] += int(correct_top1)

        transformation_data[
            "top3_correct"
        ] += int(correct_top3)

        predictions.append(
            {
                "query": query_path.name,
                "expected_id": expected_id,
                "transformation": transformation,
                "query_keypoints": len(
                    query_keypoints
                ),
                "predicted_top1": (
                    predicted_top1
                ),
                "top1_correct": (
                    correct_top1
                ),
                "top3": "|".join(top3),
                "top3_correct": (
                    correct_top3
                ),
                "best_score": (
                    rankings[0]["score"]
                ),
                "best_good_matches": (
                    rankings[0][
                        "good_matches"
                    ]
                ),
            }
        )

    evaluated = len(predictions)

    for data in (
        transformation_results.values()
    ):
        total = data["total"]

        data["top1_accuracy"] = (
            data["top1_correct"]
            / total
            if total
            else 0.0
        )

        data["top3_accuracy"] = (
            data["top3_correct"]
            / total
            if total
            else 0.0
        )

    summary = {
        "method": "ORB + Brute Force Matcher",
        "gallery_images": len(
            gallery_features
        ),
        "query_images": len(
            query_images
        ),
        "evaluated_queries": evaluated,
        "failed_queries": failed_queries,
        "top1_correct": top1_correct,
        "top1_accuracy": (
            top1_correct / evaluated
            if evaluated
            else 0.0
        ),
        "top3_correct": top3_correct,
        "top3_accuracy": (
            top3_correct / evaluated
            if evaluated
            else 0.0
        ),
        "parameters": {
            "nfeatures": nfeatures,
            "ratio_threshold": (
                ratio_threshold
            ),
            "foreground_threshold": (
                foreground_threshold
            ),
            "mask_erode_kernel": (
                mask_erode_kernel
            ),
        },
        "by_transformation": (
            transformation_results
        ),
    }

    ranking_path = (
        report_root
        / "orb_rankings.csv"
    )

    prediction_path = (
        report_root
        / "orb_predictions.csv"
    )

    summary_path = (
        report_root
        / "orb_summary.json"
    )

    with ranking_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query",
                "expected_id",
                "transformation",
                "rank",
                "candidate_id",
                "score",
                "good_matches",
                "mean_distance",
                "gallery_keypoints",
            ],
        )

        writer.writeheader()
        writer.writerows(
            ranking_rows
        )

    with prediction_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query",
                "expected_id",
                "transformation",
                "query_keypoints",
                "predicted_top1",
                "top1_correct",
                "top3",
                "top3_correct",
                "best_score",
                "best_good_matches",
            ],
        )

        writer.writeheader()
        writer.writerows(
            predictions
        )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return summary