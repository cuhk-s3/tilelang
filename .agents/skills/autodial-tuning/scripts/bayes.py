"""Small dependency-light Bayesian optimizer for finite dial spaces."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import product
from typing import Any


@dataclass(frozen=True)
class Dimension:
    name: str
    values: tuple[Any, ...]

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError(f"Bayesian dimension {self.name!r} has no values")


def _value_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


class BayesianOptimizer:
    """Use a Gaussian-process surrogate mean on a finite space."""

    def __init__(
        self, dimensions: list[Dimension], *, seed: int = 0, candidate_count: int = 512, length_scale: float | None = None
    ) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("Bayesian tuning requires numpy; activate the repository virtual environment first") from exc
        self.np = np
        self.dimensions = dimensions
        self.rng = self.np.random.default_rng(seed)
        self.candidate_count = max(candidate_count, 64)
        self.length_scale = length_scale
        self.observations: list[tuple[dict[str, Any], float]] = []
        self._seen: set[str] = set()

    def _point_key(self, point: dict[str, Any]) -> str:
        return json.dumps(point, sort_keys=True, separators=(",", ":"), default=str)

    def _random_point(self) -> dict[str, Any]:
        return {dimension.name: dimension.values[int(self.rng.integers(len(dimension.values)))] for dimension in self.dimensions}

    def _encode(self, point: dict[str, Any]):
        encoded = []
        for dimension in self.dimensions:
            key = _value_key(point[dimension.name])
            index = next(index for index, value in enumerate(dimension.values) if _value_key(value) == key)
            encoded.append(index / max(1, len(dimension.values) - 1))
        return self.np.asarray(encoded, dtype=float)

    def _candidate_points(self) -> list[dict[str, Any]]:
        if math.prod(len(dimension.values) for dimension in self.dimensions) <= self.candidate_count:
            names = [dimension.name for dimension in self.dimensions]
            points = (dict(zip(names, values, strict=True)) for values in product(*(dimension.values for dimension in self.dimensions)))
            return [point for point in points if self._point_key(point) not in self._seen]
        candidates: list[dict[str, Any]] = []
        local_seen = set(self._seen)
        attempts = 0
        max_attempts = self.candidate_count * 20
        while len(candidates) < self.candidate_count and attempts < max_attempts:
            attempts += 1
            point = self._random_point()
            key = self._point_key(point)
            if key not in local_seen:
                local_seen.add(key)
                candidates.append(point)
        return candidates

    def _preferred_points(self, candidates):
        return candidates

    def suggest(self, *, exploration: float = 0.0) -> dict[str, Any]:
        candidates = self._candidate_points()
        if not candidates:
            raise RuntimeError("The Bayesian search space is exhausted")
        if exploration and self.rng.random() < exploration:
            return candidates[int(self.rng.integers(len(candidates)))]
        candidates = self._preferred_points(candidates)
        if not self.observations:
            return candidates[int(self.rng.integers(len(candidates)))]

        np = self.np
        x_observed = np.asarray([self._encode(point) for point, _ in self.observations], dtype=float)
        y_observed = np.asarray([value for _, value in self.observations], dtype=float)
        x_candidates = np.asarray([self._encode(point) for point in candidates], dtype=float)

        length_scale = self.length_scale or max(0.08, 0.35 / math.sqrt(max(1, x_observed.shape[1])))
        distances = np.sum((x_observed[:, None, :] - x_observed[None, :, :]) ** 2, axis=2)
        kernel = np.exp(-distances / (2.0 * length_scale**2))
        kernel += np.eye(len(kernel)) * 1e-6
        try:
            alpha = np.linalg.solve(kernel, y_observed)
            cross = np.exp(-np.sum((x_candidates[:, None, :] - x_observed[None, :, :]) ** 2, axis=2) / (2.0 * length_scale**2))
            mean = cross @ alpha
        except np.linalg.LinAlgError:
            return candidates[int(self.rng.integers(len(candidates)))]

        return candidates[int(np.argmin(mean))]

    def observe(self, point: dict[str, Any], objective: float) -> None:
        key = self._point_key(point)
        if key in self._seen:
            return
        self._seen.add(key)
        self.observations.append((point, float(objective)))
