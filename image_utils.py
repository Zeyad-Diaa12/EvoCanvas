from io import BytesIO
import math
import numpy as np
from PIL import Image, ImageDraw, ImageOps

MAX_PIXELS = 16_000_000


def load_image(source, max_edge=256):
    """Open an uploaded photo, put it on a white background, and resize it."""
    with Image.open(source) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("Image must be smaller than 16 megapixels.")

        img = ImageOps.exif_transpose(img).convert("RGBA")
        white_bg = Image.new("RGB", img.size, "white")
        white_bg.paste(img, mask=img.getchannel("A"))
        white_bg.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        return np.asarray(white_bg, dtype=np.uint8).copy()


def extract_palette(image, num_colors):
    """Extract the main colors from an image using median-cut color quantization."""
    quantized = Image.fromarray(image).quantize(
        colors=num_colors,
        method=Image.Quantize.MEDIANCUT,
    )
    palette = np.asarray(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)
    used_indices = np.unique(np.asarray(quantized))
    return palette[used_indices]


def palette_to_hex(palette):
    return [f"#{int(r):02X}{int(g):02X}{int(b):02X}" for r, g, b in palette]


def parse_hex_palette(text):
    tokens = [part.lstrip("#") for part in text.replace(",", " ").split()]
    valid_chars = set("0123456789abcdefABCDEF")

    if not (1 <= len(tokens) <= 128):
        raise ValueError("Enter between 1 and 128 hex colors.")

    colors = []
    for token in tokens:
        if len(token) != 6 or any(ch not in valid_chars for ch in token):
            raise ValueError(f"Invalid hex color: '{token}'. Use 6-digit codes like #2A9D8F.")
        colors.append(list(bytes.fromhex(token)))

    return np.array(colors, dtype=np.uint8)


def compute_mse(canvas, target):
    """Average squared difference across all pixels and RGB channels."""
    diff = canvas.astype(np.float64) - target.astype(np.float64)
    return float(np.mean(diff * diff))


def compute_psnr(mse_value):
    """Convert MSE into decibels (dB). Higher PSNR means closer to the original image."""
    if mse_value <= 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse_value)


def prepare_preview(image, target_side=512, box=None):
    """Upscale a small canvas crisply and optionally draw a gold box around a shape."""
    height, width = image.shape[:2]
    scale = max(1, target_side // max(width, height))
    out_w, out_h = width * scale, height * scale
    preview = Image.fromarray(image).resize((out_w, out_h), Image.Resampling.NEAREST)

    if box is not None:
        x0, y0, x1, y1 = box
        draw = ImageDraw.Draw(preview)
        rect = [x0 * scale, y0 * scale, x1 * scale - 1, y1 * scale - 1]
        draw.rectangle(rect, outline=(255, 207, 104), width=max(2, scale))

    return preview


def make_palette_strip(palette, width=640, height=24):
    """Draw the color palette as a clean horizontal color bar."""
    count = len(palette)
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    for i, color in enumerate(palette):
        left = round(i * width / count)
        right = round((i + 1) * width / count)
        strip[:, left:right] = color
    return strip


def encode_png(image):
    buf = BytesIO()
    Image.fromarray(image).save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def make_replay_gif(frames, max_side=448):
    """Build an animated GIF from saved painting rounds."""
    total = len(frames)
    num_frames = min(100, total)
    picks = np.unique(
        np.rint((np.linspace(0.0, 1.0, num_frames) ** 1.65) * (total - 1)).astype(int)
    )

    height, width = frames[0].shape[:2]
    scale = max_side / max(width, height)
    out_size = (max(1, round(width * scale)), max(1, round(height * scale)))

    images = [
        Image.fromarray(frames[i]).resize(out_size, Image.Resampling.NEAREST)
        for i in picks
    ]
    durations = [95] * len(images)
    durations[0] = 450
    durations[-1] = 1900

    buf = BytesIO()
    images[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=False,
    )
    return buf.getvalue()
