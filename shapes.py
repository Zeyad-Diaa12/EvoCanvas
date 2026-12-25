from dataclasses import dataclass
import math
import numpy as np

SHAPE_NAMES = ("Circle", "Rectangle", "Triangle")


@dataclass
class Shape:
    kind: str      # "Circle", "Rectangle", or "Triangle"
    x: float       # center x pixel
    y: float       # center y pixel
    rx: float      # half-width (or circle radius)
    ry: float      # half-height
    angle: float   # rotation angle in radians
    alpha: float   # transparency (0.0 = invisible, 1.0 = solid)

    def to_list(self):
        return [
            SHAPE_NAMES.index(self.kind),
            self.x,
            self.y,
            self.rx,
            self.ry,
            self.angle,
            self.alpha,
        ]

    @classmethod
    def from_list(cls, values):
        kind_index = int(values[0])
        return cls(
            kind=SHAPE_NAMES[kind_index],
            x=float(values[1]),
            y=float(values[2]),
            rx=float(values[3]),
            ry=float(values[4]),
            angle=float(values[5]),
            alpha=float(values[6]),
        )


def get_shape_mask(shape, image_height, image_width):
    """Return the bounding box (x0, y0, x1, y1) and boolean mask of pixels inside the shape."""
    # Find the small rectangular area on the canvas that can contain this shape
    if shape.kind == "Circle":
        reach = shape.rx
    else:
        reach = math.hypot(shape.rx, shape.ry)

    x0 = max(0, int(math.floor(shape.x - reach)))
    x1 = min(image_width, int(math.ceil(shape.x + reach)) + 1)
    y0 = max(0, int(math.floor(shape.y - reach)))
    y1 = min(image_height, int(math.ceil(shape.y + reach)) + 1)

    if x0 >= x1 or y0 >= y1:
        return (0, 0, 0, 0), None

    # Distance of each pixel in the box from the shape's center
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    dx = xs - shape.x
    dy = ys - shape.y

    if shape.kind == "Circle":
        mask = (dx * dx + dy * dy) <= (shape.rx * shape.rx)
    else:
        # Rotate pixel coordinates by -angle so the shape is upright
        cos_a = math.cos(shape.angle)
        sin_a = math.sin(shape.angle)
        local_x = dx * cos_a + dy * sin_a
        local_y = dy * cos_a - dx * sin_a

        if shape.kind == "Rectangle":
            inside_x = np.abs(local_x) <= shape.rx
            inside_y = np.abs(local_y) <= shape.ry
            mask = inside_x & inside_y
        else:
            # Isosceles triangle: base at bottom (local_y = +ry), tip at top (local_y = -ry)
            inside_y = (local_y >= -shape.ry) & (local_y <= shape.ry)
            width_at_y = (local_y + shape.ry) / (2.0 * shape.ry) * shape.rx
            mask = inside_y & (np.abs(local_x) <= width_at_y)

    if not mask.any():
        return (0, 0, 0, 0), None

    return (x0, y0, x1, y1), mask


def get_tight_box(box, mask):
    """Shrink the box so it hugs only the pixels actually inside the shape."""
    if mask is None:
        return None
    x0, y0, _, _ = box
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (
        int(x0 + xs.min()),
        int(y0 + ys.min()),
        int(x0 + xs.max() + 1),
        int(y0 + ys.max() + 1),
    )


def blend_pixels(old_pixels, color_rgb, alpha):
    """Mix existing pixels with a new shape color using alpha transparency."""
    mixed = (1.0 - alpha) * old_pixels + alpha * color_rgb
    return np.rint(mixed).clip(0, 255)


def paint_shape(canvas, box, mask, color_rgb, alpha):
    """Draw one shape onto a copy of the canvas."""
    new_canvas = canvas.copy()
    if mask is None:
        return new_canvas

    x0, y0, x1, y1 = box
    patch = new_canvas[y0:y1, x0:x1]
    patch[mask] = blend_pixels(patch[mask], color_rgb, alpha).astype(np.uint8)
    return new_canvas


def render_from_recipe(recipe):
    """Rebuild the final painting from a saved JSON stroke list (no original photo needed)."""
    height, width = recipe["size_hw"]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for stroke in recipe["strokes"]:
        shape = Shape.from_list(stroke["params"])
        box, mask = get_shape_mask(shape, height, width)
        color = np.asarray(stroke["rgb"], dtype=float)
        canvas = paint_shape(canvas, box, mask, color, shape.alpha)

    return canvas
