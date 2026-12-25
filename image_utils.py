from io import BytesIO
import math
import numpy as np
from PIL import Image, ImageDraw, ImageOps

MAX_PIXELS = 16_000_000


def load_image(source, max_edge=64):
    with Image.open(source) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("Image must be smaller than 16 megapixels.")

        img = ImageOps.exif_transpose(img).convert("RGBA")
        canvas = Image.new("RGB", img.size, "white")
        canvas.paste(img, mask=img.getchannel("A"))
        canvas.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        return np.asarray(canvas, dtype=np.uint8).copy()


def extract_palette(image, num_colors):
    quantized = Image.fromarray(image).quantize(
        colors=num_colors,
        method=Image.Quantize.MEDIANCUT,
    )
    palette = np.asarray(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)
    used = np.unique(np.asarray(quantized))
    return palette[used]


def palette_to_hex(palette):
    return [f"#{int(r):02X}{int(g):02X}{int(b):02X}" for r, g, b in palette]


def parse_hex_palette(text):
    tokens = [part.lstrip("#") for part in text.replace(",", " ").split()]
    hex_chars = set("0123456789abcdefABCDEF")

    if not (1 <= len(tokens) <= 64):
        raise ValueError("Enter between 1 and 64 hex colors.")

    colors = []
    for token in tokens:
        if len(token) != 6 or any(ch not in hex_chars for ch in token):
            raise ValueError(f"Invalid hex color: '{token}'. Use 6-digit codes like #2A9D8F.")
        colors.append(list(bytes.fromhex(token)))

    return np.array(colors, dtype=np.uint8)


def compute_mse(canvas, target):
    diff = canvas.astype(np.float64) - target.astype(np.float64)
    return float(np.mean(diff * diff))


def compute_psnr(mse_value):
    if mse_value <= 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse_value)


def make_error_heatmap(canvas, target):
    diff = canvas.astype(np.float32) - target.astype(np.float32)
    pixel_rmse = np.sqrt(np.mean(diff * diff, axis=2))

    ceiling = max(24.0, float(pixel_rmse.max()))
    norm = np.clip(pixel_rmse / ceiling, 0.0, 1.0)

    stops = np.array([0.0, 0.25, 0.55, 0.82, 1.0], dtype=np.float32)
    ramp = np.array(
        [
            [18, 24, 38],
            [26, 130, 126],
            [240, 185, 65],
            [228, 76, 76],
            [255, 242, 215],
        ],
        dtype=np.float32,
    )

    heatmap = np.empty((*norm.shape, 3), dtype=np.uint8)
    for ch in range(3):
        heatmap[..., ch] = np.interp(norm, stops, ramp[:, ch]).astype(np.uint8)
    return heatmap


def prepare_preview(image, target_side=512, box=None):
    """Scale up a small canvas crisply and optionally draw a highlight box."""
    h, w = image.shape[:2]
    scale = max(1, target_side // max(w, h))
    out_w, out_h = w * scale, h * scale
    pil_img = Image.fromarray(image).resize((out_w, out_h), Image.Resampling.NEAREST)

    if box is not None:
        x0, y0, x1, y1 = box
        draw = ImageDraw.Draw(pil_img)
        rect = [x0 * scale, y0 * scale, x1 * scale - 1, y1 * scale - 1]
        draw.rectangle(rect, outline=(255, 207, 104), width=max(2, scale))

    return pil_img


def make_palette_strip(palette, width=640, height=24):
    """Render the active color palette as a clean horizontal swatch bar."""
    n = len(palette)
    strip = np.zeros((height, width, 3), dtype=np.uint8)
    for i, color in enumerate(palette):
        start = round(i * width / n)
        end = round((i + 1) * width / n)
        strip[:, start:end] = color
    return strip


def encode_png(image):
    buf = BytesIO()
    Image.fromarray(image).save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def make_replay_gif(frames, max_side=448):
    total = len(frames)
    n_frames = min(100, total)
    t = np.linspace(0.0, 1.0, n_frames) ** 1.65
    picks = np.unique(np.rint(t * (total - 1)).astype(int))

    h, w = frames[0].shape[:2]
    scale = max_side / max(w, h)
    out_size = (max(1, round(w * scale)), max(1, round(h * scale)))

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
