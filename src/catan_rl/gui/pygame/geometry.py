from math import sqrt, sin, cos, radians

from ...game_core.board.coordinates import (
    HexCoordinates,
    VertexCoordinates,
)
from ...game_core.enums import VertexDirection

from math import hypot

class BoardGeometry:

    def __init__(
        self,
        hex_size: float,
        origin: tuple[float, float],
    ) -> None:
        self.hex_size = hex_size
        self.origin = origin

    def hex_center(
        self,
        coordinates: HexCoordinates,
    ) -> tuple[float, float]:

        q = coordinates.q
        r = coordinates.r

        x = self.hex_size * sqrt(3) * (q + r / 2)
        y = self.hex_size * 1.5 * r

        return x + self.origin[0], y + self.origin[1]

    def hex_corners(
        self,
        coordinates: HexCoordinates,
    ) -> list[tuple[float, float]]:

        center_x, center_y = self.hex_center(coordinates)

        corners = []

        for i in range(6):
            angle = radians(60 * i - 90)

            x = center_x + self.hex_size * cos(angle)
            y = center_y + self.hex_size * sin(angle)

            corners.append((x, y))

        return corners


    def vertex_position(
        self,
        coordinates: VertexCoordinates,
    ) -> tuple[float, float]:

        x, y = self.hex_center(
            HexCoordinates(coordinates.q, coordinates.r)
        )

        if coordinates.direction == VertexDirection.N:
            y -= self.hex_size
        else:
            y += self.hex_size

        return x, y

    def midpoint(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> tuple[float, float]:

        x = (start[0] + end[0]) / 2
        y = (start[1] + end[1]) / 2

        return x, y

    def distance_to_segment(
        self,
        point: tuple[float, float],
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> float:

        px, py = point
        x1, y1 = start
        x2, y2 = end

        dx = x2 - x1
        dy = y2 - y1

        length_squared = dx * dx + dy * dy

        if length_squared == 0:
            return hypot(px - x1, py - y1)

        t = (
            (px - x1) * dx + (py - y1) * dy
        ) / length_squared

        t = max(0.0, min(1.0, t))

        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        return hypot(
            px - closest_x,
            py - closest_y,
        )