"""Two ordered doorways and an independent CPU point-path distance for Hard."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .doorway import Doorway


@dataclass(frozen=True)
class DoorwayCourse:
    doorways: tuple

    @classmethod
    def from_physics(cls, physics):
        names = {physics.model.geom(i).name for i in physics.obstacles}
        expected = {f"obstacle_{i}_{side}" for i in range(2) for side in ("lower", "upper")}
        if names != expected:
            raise ValueError("Hard requires obstacle_0_lower/upper and obstacle_1_lower/upper")
        doors = tuple(Doorway.from_physics(physics, prefix=f"obstacle_{i}") for i in range(2))
        if doors[0].x_max >= doors[1].x_min:
            raise ValueError("Hard doorways must be separated and ordered along +X")
        return cls(doors)

    @property
    def x_min(self):
        return self.doorways[0].x_min

    @property
    def x_max(self):
        return self.doorways[-1].x_max

    @property
    def y_min(self):
        return self.doorways[-1].y_min

    @property
    def y_max(self):
        return self.doorways[-1].y_max

    def features(self, position, margin):
        return np.concatenate([door.features(position, margin) for door in self.doorways])

    def clearance(self, corners, margin):
        return self.doorways[-1].clearance(corners, margin)

    def crossed(self, corners, margin):
        return self.doorways[-1].crossed(corners, margin)

    def _visible(self, start, end):
        return all(door._visible(start, end) for door in self.doorways)

    @cached_property
    def _corner_graph(self):
        corners = np.array([[x, y] for door in self.doorways
                            for x in (door.x_min, door.x_max) for y in (door.y_min, door.y_max)])
        edges = np.full((len(corners), len(corners)), np.inf)
        for i, start in enumerate(corners):
            for j in range(i):
                if self._visible(start, corners[j]):
                    edges[i, j] = edges[j, i] = np.linalg.norm(start - corners[j])
        return corners, edges

    def route_distance(self, position, target):
        """Shortest point path; this does not certify rigid-body clearance."""
        start, target = np.asarray(position), np.asarray(target)
        direct = float(np.linalg.norm(target - start))
        if self._visible(start, target):
            return direct
        corners, edges = self._corner_graph
        points = np.vstack([start, corners, target])
        graph = np.full((len(points), len(points)), np.inf)
        graph[1:-1, 1:-1] = edges
        for endpoint in (0, len(points) - 1):
            for j in range(1, len(points) - 1):
                if self._visible(points[endpoint], points[j]):
                    graph[endpoint, j] = graph[j, endpoint] = np.linalg.norm(points[endpoint] - points[j])
        distances = np.full(len(points), np.inf)
        distances[0] = 0.
        visited = np.zeros(len(points), dtype=bool)
        for _ in points:
            index = int(np.argmin(np.where(visited, np.inf, distances)))
            if visited[index] or not np.isfinite(distances[index]):
                break
            if index == len(points) - 1:
                return float(distances[index])
            visited[index] = True
            distances = np.minimum(distances, distances[index] + graph[index])
        # Safety checks handle centers inside solid walls, as in Medium.
        return direct
