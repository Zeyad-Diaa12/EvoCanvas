from dataclasses import asdict, dataclass
import csv
import io
import numpy as np

from image_utils import compute_mse, compute_psnr, make_error_heatmap, palette_to_hex
from shapes import SHAPE_NAMES, paint_shape, shape_mask_in_box, tight_box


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
        per_gen = self.num_nests + self.nests_abandoned
        return self.num_nests + self.generations_per_round * per_gen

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
    """Paints a target image one geometric shape at a time using Cuckoo Search."""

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

        blank = np.full_like(self.target, 255)
        start_mse = compute_mse(blank, self.target)

        self.frames = [blank]
        self.mse_history = [start_mse]
        self.psnr_history = [compute_psnr(start_mse)]
        self.strokes = []
        self.logs = []
        self.shape_counts = {name: 0 for name in SHAPE_NAMES}

        self.last_trial_image = blank
        self.last_trial_mse = start_mse
        self.last_trial_box = None
        self.last_trial_shape = ""
        self.current_radius = self._radius_for_round(0)

        self.evaluations = 0
        self.host_replacements = 0

    @property
    def current_round(self):
        return len(self.mse_history) - 1

    @property
    def is_finished(self):
        return self.current_round >= self.config.rounds

    def get_error_heatmap(self, round_idx=None):
        idx = self.current_round if round_idx is None else round_idx
        return make_error_heatmap(self.frames[idx], self.target)

    def _radius_for_round(self, round_idx):
        longest = max(self.height, self.width)
        return max(0.7, longest * 0.54 / (1.0 + round_idx * 0.16))

    def _spawn_nests(self, count, error_cdf, max_radius):
        nests = self.rng.random((count, 7))

        if self.config.shape_family == "Mixed":
            nests[:, 0] = np.floor(nests[:, 0] * len(SHAPE_NAMES))
        else:
            nests[:, 0] = SHAPE_NAMES.index(self.config.shape_family)

        picks = np.searchsorted(error_cdf, nests[:, 1] * error_cdf[-1], side="right")
        picks = picks.clip(0, self.width * self.height - 1)
        nests[:, 1] = picks % self.width
        nests[:, 2] = picks // self.width

        nests[:, 3:5] = 0.51 + max_radius * (nests[:, 3:5] ** 2)
        nests[:, 5] *= 2.0 * np.pi
        nests[:, 6] = (0.38 + 0.62 * nests[:, 6]) if self.config.translucent else 1.0
        return nests

    def _levy_flight(self, nests, max_radius):
        u, v = self.rng.normal(size=(2, len(nests), 6))
        step = u / (np.maximum(np.abs(v), 1e-12) ** (1.0 / 1.5))

        move = max(0.6, max_radius * 0.24)
        scales = np.array([move, move, move * 0.6, move * 0.6, 0.27, 0.13])
        nests[:, 1:] += self.config.levy_scale * step * scales

        low = [0.0, 0.0, 0.51, 0.51]
        high = [self.width - 1.0, self.height - 1.0, max_radius + 1.0, max_radius + 1.0]
        nests[:, 1:5] = np.clip(nests[:, 1:5], low, high)
        nests[:, 5] %= 2.0 * np.pi
        nests[:, 6] = nests[:, 6].clip(0.18, 1.0) if self.config.translucent else 1.0
        return nests

    def _evaluate_nests(self, nests, canvas_f, pixel_errors, base_error_sum):
        costs = np.empty(len(nests), dtype=np.float64)
        colors = np.empty((len(nests), 3), dtype=np.float32)
        total_channels = float(self.target.size)

        for i, params in enumerate(nests):
            box, mask = shape_mask_in_box(params, self.height, self.width)
            if mask is None:
                costs[i] = base_error_sum / total_channels
                colors[i] = self.palette_f[0]
                continue

            x0, y0, x1, y1 = box
            alpha = float(params[6])
            old_rgb = canvas_f[y0:y1, x0:x1][mask]
            target_rgb = self.target_f[y0:y1, x0:x1][mask]

            # Ideal continuous RGB color for this shape and opacity
            ideal_color = np.mean(old_rgb + (target_rgb - old_rgb) / alpha, axis=0)

            # Snap to the closest available palette color
            dists = ((self.palette_f - ideal_color) ** 2).sum(axis=1)
            chosen = self.palette_f[int(np.argmin(dists))]
            colors[i] = chosen

            # Score exact 8-bit rounded blend only over covered pixels
            blended = np.rint((1.0 - alpha) * old_rgb + alpha * chosen).clip(0, 255)
            new_err = ((blended - target_rgb) ** 2).sum(dtype=np.float64)
            old_err = pixel_errors[y0:y1, x0:x1][mask].sum(dtype=np.float64)
            costs[i] = (base_error_sum + (new_err - old_err)) / total_channels

        self.evaluations += len(nests)
        return costs, colors

    def step(self):
        if self.is_finished:
            return

        cfg = self.config
        n = cfg.num_nests
        canvas = self.frames[-1]

        canvas_f = canvas.astype(np.float32)
        pixel_errors = ((canvas_f - self.target_f) ** 2).sum(axis=2)
        base_error_sum = float(pixel_errors.sum(dtype=np.float64))

        flat_errors = pixel_errors.ravel()
        error_cdf = np.cumsum(flat_errors + flat_errors.mean() * 0.1 + 1e-8)
        radius = self._radius_for_round(self.current_round)
        self.current_radius = radius

        nests = self._spawn_nests(n, error_cdf, radius)
        costs, colors = self._evaluate_nests(nests, canvas_f, pixel_errors, base_error_sum)

        trials, trial_costs, trial_colors = nests, costs, colors
        for _ in range(cfg.generations_per_round):
            parents = nests[self.rng.integers(n, size=n)].copy()
            trials = self._levy_flight(parents, radius)
            trial_costs, trial_colors = self._evaluate_nests(
                trials, canvas_f, pixel_errors, base_error_sum
            )

            hosts = self.rng.integers(n, size=n)
            for i, host in enumerate(hosts):
                if trial_costs[i] < costs[host]:
                    costs[host] = trial_costs[i]
                    colors[host] = trial_colors[i]
                    nests[host] = trials[i]
                    self.host_replacements += 1

            drop = cfg.nests_abandoned
            if drop > 0:
                worst = np.argsort(costs, kind="stable")[-drop:]
                nests[worst] = self._spawn_nests(drop, error_cdf, radius)
                costs[worst], colors[worst] = self._evaluate_nests(
                    nests[worst], canvas_f, pixel_errors, base_error_sum
                )

        # Record the last Lévy flight trial for live preview
        challenger = trials[-1]
        t_box, t_mask = shape_mask_in_box(challenger, self.height, self.width)
        self.last_trial_box = tight_box(t_box, t_mask)
        self.last_trial_image = paint_shape(canvas, t_box, t_mask, trial_colors[-1], float(challenger[6]))
        self.last_trial_mse = float(trial_costs[-1])
        self.last_trial_shape = SHAPE_NAMES[int(challenger[0])]

        # Only add the best shape if it strictly lowers overall MSE
        best = int(np.argmin(costs))
        best_cost = float(costs[best])
        accepted = best_cost < self.mse_history[-1]
        added_shape = ""

        if accepted:
            params = nests[best]
            b_box, b_mask = shape_mask_in_box(params, self.height, self.width)
            canvas = paint_shape(canvas, b_box, b_mask, colors[best], float(params[6]))
            added_shape = SHAPE_NAMES[int(params[0])]
            self.shape_counts[added_shape] += 1
            self.strokes.append(
                {
                    "round": self.current_round + 1,
                    "shape": added_shape,
                    "params": params.tolist(),
                    "rgb": colors[best].astype(int).tolist(),
                }
            )

        new_mse = best_cost if accepted else self.mse_history[-1]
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
            round(self._radius_for_round(0), 3),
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
