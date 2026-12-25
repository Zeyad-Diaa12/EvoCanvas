from dataclasses import asdict, dataclass
import csv
import io
import math
import numpy as np

from image_utils import compute_mse, compute_psnr, palette_to_hex
from shapes import (
    SHAPE_NAMES,
    Shape,
    blend_pixels,
    get_shape_mask,
    get_tight_box,
    paint_shape,
)


@dataclass(frozen=True)
class SearchConfig:
    rounds: int = 200
    num_nests: int = 12
    abandonment_rate: float = 0.25
    generations_per_round: int = 2
    shape_family: str = "Mixed"
    seed: int = 42
    translucent: bool = True
    levy_scale: float = 1.0

    @property
    def nests_abandoned(self):
        return min(self.num_nests - 1, round(self.num_nests * self.abandonment_rate))

    @property
    def evals_per_round(self):
        per_generation = self.num_nests + self.nests_abandoned
        return self.num_nests + self.generations_per_round * per_generation

    @property
    def total_evals(self):
        return self.rounds * self.evals_per_round


@dataclass(frozen=True)
class RoundStats:
    round_num: int
    shapes_added: int
    evaluations: int
    host_replacements: int
    accepted: bool
    trial_mse: float
    best_mse: float
    psnr_db: float
    radius: float
    shape_type: str = ""


class CuckooPainter:
    """Rebuilds an image one geometric shape at a time using Cuckoo Search."""

    def __init__(self, target, palette, config=None):
        config = config or SearchConfig()
        assert config.rounds > 0
        assert config.num_nests >= 2
        assert 0.0 <= config.abandonment_rate < 1.0
        assert config.generations_per_round >= 1

        self.config = config
        self.target = np.array(target, dtype=np.uint8)
        self.target_f = self.target.astype(np.float32)
        self.height, self.width, _ = self.target.shape

        self.palette = np.asarray(palette, dtype=np.uint8)
        self.palette_f = self.palette.astype(np.float32)
        self.rng = np.random.default_rng(config.seed)

        # Start from a completely white canvas
        white_canvas = np.full_like(self.target, 255)
        start_mse = compute_mse(white_canvas, self.target)

        self.frames = [white_canvas]
        self.mse_history = [start_mse]
        self.psnr_history = [compute_psnr(start_mse)]
        self.strokes = []
        self.logs = []
        self.shape_counts = {name: 0 for name in SHAPE_NAMES}

        self.last_trial_image = white_canvas
        self.last_trial_mse = start_mse
        self.last_trial_box = None
        self.last_trial_shape = ""
        self.current_radius = self._max_radius_for_round(0)

        self.evaluations = 0
        self.host_replacements = 0

    @property
    def current_round(self):
        return len(self.mse_history) - 1

    @property
    def is_finished(self):
        return self.current_round >= self.config.rounds

    def _max_radius_for_round(self, round_idx):
        """Start with big shapes early, then shrink to smaller shapes for fine details."""
        longest_side = max(self.height, self.width)
        return max(0.7, (longest_side * 0.54) / (1.0 + round_idx * 0.16))

    def _random_shape(self, error_cdf, max_radius):
        """Create one random candidate shape (a nest), biased toward high-error pixels."""
        if self.config.shape_family == "Mixed":
            kind = SHAPE_NAMES[int(self.rng.integers(len(SHAPE_NAMES)))]
        else:
            kind = self.config.shape_family

        # Pick a pixel location with higher probability where the canvas error is still high
        pick = int(np.searchsorted(error_cdf, self.rng.random() * error_cdf[-1], side="right"))
        pick = min(pick, self.width * self.height - 1)
        x = float(pick % self.width)
        y = float(pick // self.width)

        # Squaring random() makes smaller shapes slightly more common while still allowing big ones
        rx = 0.51 + max_radius * (self.rng.random() ** 2)
        ry = 0.51 + max_radius * (self.rng.random() ** 2)
        angle = self.rng.random() * 2.0 * math.pi
        alpha = (0.38 + 0.62 * self.rng.random()) if self.config.translucent else 1.0

        return Shape(kind=kind, x=x, y=y, rx=rx, ry=ry, angle=angle, alpha=alpha)

    def _levy_flight(self, parent, max_radius):
        """Mutate a shape using heavy-tailed Lévy steps (mostly small tweaks, occasional big jumps)."""
        u = self.rng.normal(size=6)
        v = self.rng.normal(size=6)
        steps = u / (np.maximum(np.abs(v), 1e-12) ** (1.0 / 1.5))

        step_x, step_y, step_rx, step_ry, step_angle, step_alpha = steps
        move = max(0.6, max_radius * 0.24) * self.config.levy_scale

        new_x = float(np.clip(parent.x + step_x * move, 0.0, self.width - 1.0))
        new_y = float(np.clip(parent.y + step_y * move, 0.0, self.height - 1.0))
        new_rx = float(np.clip(parent.rx + step_rx * move * 0.6, 0.51, max_radius + 1.0))
        new_ry = float(np.clip(parent.ry + step_ry * move * 0.6, 0.51, max_radius + 1.0))
        new_angle = (parent.angle + step_angle * 0.27 * self.config.levy_scale) % (2.0 * math.pi)

        if self.config.translucent:
            new_alpha = float(np.clip(parent.alpha + step_alpha * 0.13 * self.config.levy_scale, 0.18, 1.0))
        else:
            new_alpha = 1.0

        return Shape(
            kind=parent.kind,
            x=new_x,
            y=new_y,
            rx=new_rx,
            ry=new_ry,
            angle=new_angle,
            alpha=new_alpha,
        )

    def _find_best_color(self, old_pixels, target_pixels, alpha):
        """Calculate the ideal color for these pixels, then snap to the closest palette color."""
        ideal_rgb = np.mean(old_pixels + (target_pixels - old_pixels) / alpha, axis=0)
        distances = ((self.palette_f - ideal_rgb) ** 2).sum(axis=1)
        closest_index = int(np.argmin(distances))
        return self.palette_f[closest_index]

    def _score_shape(self, shape, canvas_f, pixel_errors, total_error):
        """Find a shape's best palette color and compute the new full-image MSE."""
        self.evaluations += 1
        total_channels = float(self.target.size)

        box, mask = get_shape_mask(shape, self.height, self.width)
        if mask is None:
            return total_error / total_channels, self.palette_f[0]

        x0, y0, x1, y1 = box
        old_pixels = canvas_f[y0:y1, x0:x1][mask]
        target_pixels = self.target_f[y0:y1, x0:x1][mask]

        chosen_color = self._find_best_color(old_pixels, target_pixels, shape.alpha)
        blended = blend_pixels(old_pixels, chosen_color, shape.alpha)

        # Only the pixels covered by this shape changed, so update the total error directly
        new_patch_error = ((blended - target_pixels) ** 2).sum(dtype=np.float64)
        old_patch_error = pixel_errors[y0:y1, x0:x1][mask].sum(dtype=np.float64)
        new_mse = (total_error - old_patch_error + new_patch_error) / total_channels

        return new_mse, chosen_color

    def _score_population(self, shapes, canvas_f, pixel_errors, total_error):
        scores = []
        colors = []
        for shape in shapes:
            mse_val, color = self._score_shape(shape, canvas_f, pixel_errors, total_error)
            scores.append(mse_val)
            colors.append(color)
        return scores, colors

    def step(self):
        """Run one round of Cuckoo Search and add at most one winning shape."""
        if self.is_finished:
            return

        cfg = self.config
        n = cfg.num_nests
        canvas = self.frames[-1]

        # Measure where the current canvas still differs from the target image
        canvas_f = canvas.astype(np.float32)
        pixel_errors = ((canvas_f - self.target_f) ** 2).sum(axis=2)
        total_error = float(pixel_errors.sum(dtype=np.float64))

        flat_errors = pixel_errors.ravel()
        error_cdf = np.cumsum(flat_errors + flat_errors.mean() * 0.1 + 1e-8)

        radius = self._max_radius_for_round(self.current_round)
        self.current_radius = radius

        # 1. Initialize population of nests
        nests = [self._random_shape(error_cdf, radius) for _ in range(n)]
        scores, colors = self._score_population(nests, canvas_f, pixel_errors, total_error)

        # 2. Evolve nests over generations
        cuckoos, cuckoo_scores, cuckoo_colors = nests, scores, colors
        for _ in range(cfg.generations_per_round):
            # (a) Generate new cuckoo candidates via Lévy flights
            cuckoos = [
                self._levy_flight(nests[int(self.rng.integers(n))], radius)
                for _ in range(n)
            ]
            cuckoo_scores, cuckoo_colors = self._score_population(
                cuckoos, canvas_f, pixel_errors, total_error
            )

            # (b) Each cuckoo competes against a random host nest
            for i in range(n):
                host = int(self.rng.integers(n))
                if cuckoo_scores[i] < scores[host]:
                    nests[host] = cuckoos[i]
                    scores[host] = cuckoo_scores[i]
                    colors[host] = cuckoo_colors[i]
                    self.host_replacements += 1

            # (c) Abandon the worst nests and replace them with fresh random shapes
            drop = cfg.nests_abandoned
            if drop > 0:
                worst_indices = np.argsort(scores, kind="stable")[-drop:]
                for idx in worst_indices:
                    fresh_shape = self._random_shape(error_cdf, radius)
                    nests[idx] = fresh_shape
                    scores[idx], colors[idx] = self._score_shape(
                        fresh_shape, canvas_f, pixel_errors, total_error
                    )

        # Save the last Lévy flight trial so the UI can show what was just tested
        trial_shape = cuckoos[-1]
        t_box, t_mask = get_shape_mask(trial_shape, self.height, self.width)
        self.last_trial_box = get_tight_box(t_box, t_mask)
        self.last_trial_image = paint_shape(canvas, t_box, t_mask, cuckoo_colors[-1], trial_shape.alpha)
        self.last_trial_mse = float(cuckoo_scores[-1])
        self.last_trial_shape = trial_shape.kind

        # 3. Commit the single best nest only if it strictly lowers the canvas error
        best_idx = int(np.argmin(scores))
        best_mse = float(scores[best_idx])
        accepted = best_mse < self.mse_history[-1]
        added_shape = ""

        if accepted:
            winner = nests[best_idx]
            w_box, w_mask = get_shape_mask(winner, self.height, self.width)
            canvas = paint_shape(canvas, w_box, w_mask, colors[best_idx], winner.alpha)
            added_shape = winner.kind
            self.shape_counts[added_shape] += 1
            self.strokes.append(
                {
                    "round": self.current_round + 1,
                    "shape": added_shape,
                    "params": winner.to_list(),
                    "rgb": colors[best_idx].astype(int).tolist(),
                }
            )

        new_mse = best_mse if accepted else self.mse_history[-1]
        new_psnr = compute_psnr(new_mse)

        self.frames.append(canvas)
        self.mse_history.append(new_mse)
        self.psnr_history.append(new_psnr)
        self.logs.append(
            RoundStats(
                round_num=self.current_round,
                shapes_added=len(self.strokes),
                evaluations=self.evaluations,
                host_replacements=self.host_replacements,
                accepted=accepted,
                trial_mse=self.last_trial_mse,
                best_mse=new_mse,
                psnr_db=new_psnr,
                radius=radius,
                shape_type=added_shape,
            )
        )

    def to_recipe(self):
        return {
            "size_hw": [self.height, self.width],
            "background": "#FFFFFF",
            "palette": palette_to_hex(self.palette),
            "config": asdict(self.config),
            "round": self.current_round,
            "strokes": self.strokes,
            "fields": [
                "shape (0=Circle, 1=Rectangle, 2=Triangle)",
                "x",
                "y",
                "half_width_or_radius",
                "half_height",
                "angle_rad",
                "alpha",
            ],
        }

    def to_csv(self):
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "round",
            "shapes_added",
            "evaluations",
            "host_replacements",
            "accepted",
            "last_flight_mse",
            "best_mse",
            "psnr_db",
            "search_radius",
            "shape_type",
        ])
        writer.writerow([
            0, 0, 0, 0, False,
            self.mse_history[0],
            self.mse_history[0],
            self.psnr_history[0],
            round(self._max_radius_for_round(0), 3),
            "",
        ])
        for row in self.logs:
            writer.writerow([
                row.round_num,
                row.shapes_added,
                row.evaluations,
                row.host_replacements,
                row.accepted,
                row.trial_mse,
                row.best_mse,
                row.psnr_db,
                round(row.radius, 3),
                row.shape_type,
            ])
        return buf.getvalue()
