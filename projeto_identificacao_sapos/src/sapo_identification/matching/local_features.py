from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..data import list_images
from ..evaluation import (
    evaluate_ranking,
    finalize_transformation_results,
    update_transformation_results,
    write_csv,
    write_json,
)
from .common import extract_identity


def _extract_features(
    image_path: Path,
    detector,
    foreground_threshold: int,
    mask_erode_kernel: int,
):
    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise ValueError(
            f"Não foi possível abrir "
            f"{image_path}"
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    foreground = (
        np.max(
            image,
            axis=2,
        )
        > foreground_threshold
    ).astype(
        np.uint8
    ) * 255

    if mask_erode_kernel > 1:
        kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (
                    mask_erode_kernel,
                    mask_erode_kernel,
                ),
            )
        )

        foreground = cv2.erode(
            foreground,
            kernel,
        )

    return detector.detectAndCompute(
        gray,
        foreground,
    )


def _compare_descriptors(
    query_descriptors,
    gallery_descriptors,
    matcher: cv2.BFMatcher,
    ratio_threshold: float,
    empty_distance: float,
) -> dict[str, float | int]:
    if (
        query_descriptors is None
        or gallery_descriptors is None
        or len(query_descriptors) < 2
        or len(gallery_descriptors) < 2
    ):
        return {
            "score": 0.0,
            "good_matches": 0,
            "mean_distance": empty_distance,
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
            good_matches.append(
                first
            )

    if not good_matches:
        return {
            "score": 0.0,
            "good_matches": 0,
            "mean_distance": empty_distance,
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
        "good_matches": len(
            good_matches
        ),
        "mean_distance": (
            mean_distance
        ),
    }


def run_local_feature_experiment(
    gallery_dir: str | Path,
    queries_dir: str | Path,
    reports_dir: str | Path,
    detector,
    matcher_norm: int,
    method_name: str,
    report_prefix: str,
    nfeatures: int,
    ratio_threshold: float,
    foreground_threshold: int,
    mask_erode_kernel: int,
    empty_distance: float,
) -> dict:
    gallery_root = Path(
        gallery_dir
    )

    queries_root = Path(
        queries_dir
    )

    report_root = Path(
        reports_dir
    )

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
            "Nenhuma imagem encontrada "
            "na galeria."
        )

    if not query_images:
        raise ValueError(
            "Nenhuma query encontrada."
        )

    matcher = cv2.BFMatcher(
        matcher_norm,
        crossCheck=False,
    )

    gallery_features = {}

    for image_path in gallery_images:
        individual_id = (
            image_path.stem.upper()
        )

        if (
            individual_id
            in gallery_features
        ):
            raise ValueError(
                "Indivíduo duplicado "
                "na galeria: "
                f"{individual_id}"
            )

        (
            keypoints,
            descriptors,
        ) = _extract_features(
            image_path,
            detector,
            foreground_threshold,
            mask_erode_kernel,
        )

        gallery_features[
            individual_id
        ] = {
            "keypoints": len(
                keypoints
            ),
            "descriptors": (
                descriptors
            ),
        }

    ranking_rows = []
    predictions = []

    top1_correct = 0
    top3_correct = 0
    failed_queries = 0

    transformation_results = {}

    for query_path in query_images:
        (
            expected_id,
            transformation,
        ) = extract_identity(
            query_path
        )

        if (
            expected_id
            not in gallery_features
        ):
            print(
                "Referência não encontrada "
                f"para: {query_path.name}"
            )

            failed_queries += 1
            continue

        try:
            (
                query_keypoints,
                query_descriptors,
            ) = _extract_features(
                query_path,
                detector,
                foreground_threshold,
                mask_erode_kernel,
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

            comparison = (
                _compare_descriptors(
                    query_descriptors,
                    gallery_data[
                        "descriptors"
                    ],
                    matcher,
                    ratio_threshold,
                    empty_distance,
                )
            )

            rankings.append(
                {
                    "candidate_id": (
                        candidate_id
                    ),
                    "score": (
                        comparison[
                            "score"
                        ]
                    ),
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
                -item[
                    "good_matches"
                ],
                item[
                    "mean_distance"
                ],
            )
        )

        for (
            rank,
            result,
        ) in enumerate(
            rankings,
            start=1,
        ):
            ranking_rows.append(
                {
                    "query": (
                        query_path.name
                    ),
                    "expected_id": (
                        expected_id
                    ),
                    "transformation": (
                        transformation
                    ),
                    "rank": rank,
                    **result,
                }
            )

        evaluation = (
            evaluate_ranking(
                rankings,
                expected_id,
            )
        )

        top1_correct += int(
            evaluation[
                "top1_correct"
            ]
        )

        top3_correct += int(
            evaluation[
                "top3_correct"
            ]
        )

        update_transformation_results(
            transformation_results,
            transformation,
            evaluation[
                "top1_correct"
            ],
            evaluation[
                "top3_correct"
            ],
        )

        predictions.append(
            {
                "query": (
                    query_path.name
                ),
                "expected_id": (
                    expected_id
                ),
                "transformation": (
                    transformation
                ),
                "query_keypoints": len(
                    query_keypoints
                ),
                "predicted_top1": (
                    evaluation[
                        "predicted_top1"
                    ]
                ),
                "top1_correct": (
                    evaluation[
                        "top1_correct"
                    ]
                ),
                "top3": "|".join(
                    evaluation[
                        "top3"
                    ]
                ),
                "top3_correct": (
                    evaluation[
                        "top3_correct"
                    ]
                ),
                "best_score": (
                    rankings[0][
                        "score"
                    ]
                ),
                "best_good_matches": (
                    rankings[0][
                        "good_matches"
                    ]
                ),
            }
        )

    evaluated = len(
        predictions
    )

    finalize_transformation_results(
        transformation_results
    )

    summary = {
        "method": method_name,
        "gallery_images": len(
            gallery_features
        ),
        "query_images": len(
            query_images
        ),
        "evaluated_queries": (
            evaluated
        ),
        "failed_queries": (
            failed_queries
        ),
        "top1_correct": (
            top1_correct
        ),
        "top1_accuracy": (
            top1_correct / evaluated
            if evaluated
            else 0.0
        ),
        "top3_correct": (
            top3_correct
        ),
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

    write_csv(
        report_root
        / f"{report_prefix}_rankings.csv",
        [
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
        ranking_rows,
    )

    write_csv(
        report_root
        / f"{report_prefix}_predictions.csv",
        [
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
        predictions,
    )

    write_json(
        report_root
        / f"{report_prefix}_summary.json",
        summary,
    )

    return summary