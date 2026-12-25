import math
import numpy as np

SHAPE_NAMES = ("Circle", "Rectangle", "Triangle")


def shape_mask_in_box(params, height, width):
    """Compute a shape's tight bounding box and boolean mask inside that box.

    params = [kind, cx, cy, rx, ry, angle, alpha]
      kind: 0 = Circle, 1 = Rectangle, 2 = Triangle
    """
    kind = int(params[0])
    cx, cy, rx, ry, angle = (
        float(params[1]),
        float(params[2]),
        float(params[3]),
        float(params[4]),
        float(params[5]),
    )

    extent = rx if kind == 0 else math.hypot(rx, ry)
    x0 = max(0, int(math.floor(cx - extent)))
    x1 = min(width, int(math.ceil(cx + extent)) + 1)
    y0 = max(0, int(math.floor(cy - extent)))
    y1 = min(height, int(math.ceil(cy + extent)) + 1)

    if x0 >= x1 or y0 >= y1:
        return (0, 0, 0, 0), None

    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    dx = xs - cx
    dy = ys - cy

    if kind == 0:
        mask = (dx * dx + dy * dy) <= (rx * rx)
    else:
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        lx = dx * cos_a + dy * sin_a
        ly = dy * cos_a - dx * sin_a
        if kind == 1:
            mask = (np.abs(lx) <= rx) & (np.abs(ly) <= ry)
        else:
            mask = (
                (ly >= -ry)
                & (ly <= ry)
                & (np.abs(lx) * 2.0 * ry <= (ly + ry) * rx)
            )

    if not mask.any():
        return (0, 0, 0, 0), None

    return (x0, y0, x1, y1), mask


def tight_box(box, mask):
    """Shrink a bounding box to only the pixels actually covered by `mask`."""
    if mask is None:
        return None
    x0, y0, _, _ = box
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return (int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max() + 1), int(y0 + ys.max() + 1))


def paint_shape(canvas, box, mask, color_rgb, alpha):
    out = canvas.copy()
    if mask is None:
        return out
    x0, y0, x1, y1 = box
    patch = out[y0:y1, x0:x1]
    blended = (1.0 - alpha) * patch[mask] + alpha * color_rgb
    patch[mask] = np.rint(blended).clip(0, 255).astype(np.uint8)
    return out


def render_from_recipe(recipe):
    height, width = recipe["size_hw"]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for stroke in recipe["strokes"]:
        params = np.asarray(stroke["params"], dtype=float)
        box, mask = shape_mask_in_box(params, height, width)
        color = np.asarray(stroke["rgb"], dtype=float)
        canvas = paint_shape(canvas, box, mask, color, float(params[6]))

    return canvas
