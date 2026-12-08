"""Text and motion encoder implementations."""

from .paired_contrastive import PairContrastiveTMR
from .paired_posterior import PairPosteriorTMR
from .position import PositionTMR


def tmr_architecture(dataset):
    if dataset == "interhuman":
        return PairPosteriorTMR
    if dataset == "interx":
        return PairContrastiveTMR
    return PositionTMR
