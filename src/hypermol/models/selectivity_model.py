from __future__ import annotations

from hypermol.models.yield_model import YieldPredictionModel


class SelectivityPredictionModel(YieldPredictionModel):
    """Scalar selectivity regression model sharing the reaction hypergraph path."""
