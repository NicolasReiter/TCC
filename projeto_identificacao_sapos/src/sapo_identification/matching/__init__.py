from .orb import run_orb_experiment
from .sift import run_sift_experiment


def run_deep_embedding_experiment(
    *args,
    **kwargs,
):
    from .deep_embedding import (
        run_deep_embedding_experiment as _run_deep_embedding_experiment,
    )

    return _run_deep_embedding_experiment(
        *args,
        **kwargs,
    )


__all__ = [
    "run_orb_experiment",
    "run_sift_experiment",
    "run_deep_embedding_experiment",
]