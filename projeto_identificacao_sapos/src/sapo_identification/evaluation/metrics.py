from __future__ import annotations


def evaluate_ranking(
    rankings: list[dict],
    expected_id: str,
) -> dict:
    predicted_top1 = (
        rankings[0]["candidate_id"]
    )

    top3 = [
        item["candidate_id"]
        for item in rankings[:3]
    ]

    return {
        "predicted_top1": predicted_top1,
        "top3": top3,
        "top1_correct": (
            predicted_top1
            == expected_id
        ),
        "top3_correct": (
            expected_id in top3
        ),
    }


def update_transformation_results(
    results: dict,
    transformation: str,
    top1_correct: bool,
    top3_correct: bool,
) -> None:
    data = results.setdefault(
        transformation,
        {
            "total": 0,
            "top1_correct": 0,
            "top3_correct": 0,
        },
    )

    data["total"] += 1

    data["top1_correct"] += int(
        top1_correct
    )

    data["top3_correct"] += int(
        top3_correct
    )


def finalize_transformation_results(
    results: dict,
) -> None:
    for data in results.values():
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