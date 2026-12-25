"""The shapes we paint with, and how to draw them on a canvas."""
from dataclasses import dataclass
import math

import numpy as np

SHAPE_NAMES = ("Circle", "Rectangle", "Triangle")


@dataclass
class Shape:
    """A shape with its center, half width, half height, angle and opacity."""
    kind: str
    x: float
    y: float
    rx: float
    ry: float
    angle: float
    alpha: float


def shape_mask(shape, height, width):
    """Return the area around a shape and which of its pixels are inside the shape."""
    if shape.kind == "Circle":
        reach = shape.rx
    else:
        reach = math.hypot(shape.rx, shape.ry)

    left = max(0, math.floor(shape.x - reach))
    right = min(width, math.ceil(shape.x + reach) + 1)
    top = max(0, math.floor(shape.y - reach))
    bottom = min(height, math.ceil(shape.y + reach) + 1)
    area = (slice(top, bottom), slice(left, right))

    dx = np.arange(left, right, dtype=np.float32)[None, :] - shape.x
    dy = np.arange(top, bottom, dtype=np.float32)[:, None] - shape.y

    if shape.kind == "Circle":
        return area, dx**2 + dy**2 <= shape.rx**2

    cos, sin = math.cos(shape.angle), math.sin(shape.angle)
    across = np.abs(dx * cos + dy * sin)
    down = dy * cos - dx * sin
    inside_height = np.abs(down) <= shape.ry

    if shape.kind == "Rectangle":
        return area, inside_height & (across <= shape.rx)

    half_width = shape.rx * (down + shape.ry) / (2 * shape.ry)
    return area, inside_height & (across <= half_width)


def shape_box(shape, height, width):
    """Return (left, top, right, bottom) of the visible part of a shape."""
    (rows, cols), mask = shape_mask(shape, height, width)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (
        int(cols.start + xs.min()),
        int(rows.start + ys.min()),
        int(cols.start + xs.max()) + 1,
        int(rows.start + ys.max()) + 1,
    )


def blend(pixels, color, alpha):
    """Mix a color into some pixels and round to whole color values."""
    return np.rint((1 - alpha) * pixels + alpha * color).clip(0, 255)


def paint_shape(canvas, shape, color):
    """Draw one shape on the canvas."""
    area, mask = shape_mask(shape, *canvas.shape[:2])
    canvas[area][mask] = blend(canvas[area][mask], color, shape.alpha)
