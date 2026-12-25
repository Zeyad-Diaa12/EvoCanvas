"""Loading pictures, choosing colors and measuring error."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageOps

MAX_PIXELS = 16_000_000


def load_image(source, max_edge=256):
    """Open a picture, fill transparent parts with white, and shrink it."""
    with Image.open(source) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("Image must be smaller than 16 megapixels.")

        img = ImageOps.exif_transpose(img).convert("RGBA")
        picture = Image.new("RGB", img.size, "white")
        picture.paste(img, mask=img.getchannel("A"))
        picture.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        return np.array(picture)


def extract_palette(image, num_colors):
    """Pick the main colors of a picture with median cut."""
    quantized = Image.fromarray(image).quantize(num_colors, Image.Quantize.MEDIANCUT)
    palette = np.array(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)
    return palette[np.unique(np.asarray(quantized))]


def palette_to_hex(palette):
    return [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette.tolist()]


def parse_hex_palette(text):
    codes = text.replace(",", " ").replace("#", " ").split()
    if not 1 <= len(codes) <= 128:
        raise ValueError("Enter between 1 and 128 hex colors.")

    colors = []
    for code in codes:
        try:
            r, g, b = bytes.fromhex(code)
        except ValueError:
            raise ValueError(f"Invalid hex color: '{code}'. Use 6-digit codes like #2A9D8F.") from None
        colors.append((r, g, b))
    return np.array(colors, dtype=np.uint8)


def compute_mse(canvas, target):
    """Mean squared error over all pixels and color channels."""
    return float(np.mean((canvas.astype(float) - target) ** 2))


def compute_psnr(mse):
    """Turn MSE into decibels. A higher value means a closer match."""
    if mse == 0:
        return math.inf
    return 10 * math.log10(255**2 / mse)


def enlarge(image, size=512, box=None):
    """Scale a small canvas up for display, with an optional gold box on it."""
    height, width = image.shape[:2]
    scale = max(1, size // max(width, height))
    picture = Image.fromarray(image).resize((width * scale, height * scale), Image.Resampling.NEAREST)

    if box is not None:
        left, top, right, bottom = (edge * scale for edge in box)
        ImageDraw.Draw(picture).rectangle(
            (left, top, right - 1, bottom - 1), outline=(255, 207, 104), width=max(2, scale)
        )
    return picture


def palette_strip(palette, width=640, height=24):
    """Draw the palette as a row of color blocks."""
    columns = np.arange(width) * len(palette) // width
    return np.tile(palette[columns], (height, 1, 1))
