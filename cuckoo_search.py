"""Paint a picture out of simple shapes, choosing every shape with Cuckoo Search."""
from dataclasses import dataclass
import math
import time

import numpy as np

from image_utils import compute_mse, compute_psnr
from shapes import SHAPE_NAMES, Shape, blend, paint_shape, shape_mask

LEVY_BETA = 1.5
LEVY_SIGMA = (
    math.gamma(1 + LEVY_BETA) * math.sin(math.pi * LEVY_BETA / 2)
    / (math.gamma((1 + LEVY_BETA) / 2) * LEVY_BETA * 2 ** ((LEVY_BETA - 1) / 2))
) ** (1 / LEVY_BETA)

FIRST_RADIUS = 0.5
LAST_RADIUS = 0.02


@dataclass(frozen=True)
class SearchConfig:
    rounds: int = 200
    num_nests: int = 12
    generations_per_round: int = 10
    abandonment_rate: float = 0.25
    best_parent_rate: float = 0.5
    shrink_steps: bool = True
    levy_scale: float = 1.0
    shape_family: str = "Mixed"
    translucent: bool = True
    seed: int = 42

    def __post_init__(self):
        if self.rounds < 1 or self.generations_per_round < 1:
            raise ValueError("Rounds and generations must be at least 1.")
        if self.num_nests < 2:
            raise ValueError("Cuckoo Search needs at least 2 nests.")
        if not 0 <= self.abandonment_rate < 1:
            raise ValueError("The abandonment rate must be from 0 up to 1.")
        if not 0 <= self.best_parent_rate <= 1:
            raise ValueError("The best parent rate must be between 0 and 1.")
        if self.shape_family not in ("Mixed", *SHAPE_NAMES):
            raise ValueError(f"Unknown shape: {self.shape_family}")

    @property
    def nests_abandoned(self):
        return min(self.num_nests - 1, round(self.num_nests * self.abandonment_rate))

    @property
    def evals_per_round(self):
        per_generation = self.num_nests + self.nests_abandoned
        return self.num_nests + self.generations_per_round * per_generation


@dataclass
class Nest:
    """A candidate shape and the canvas error it would leave."""
    shape: Shape
    color: np.ndarray
    mse: float


@dataclass
class RoundResult:
    """The state of the painting after a round."""
    round: int
    mse: float
    psnr: float
    shapes: int
    evaluations: int
    seconds: float


def clamp(value, low, high):
    return max(low, min(high, value))


def levy_steps(rng, count):
    """Mostly small random steps, with a big jump now and then."""
    u = rng.normal(0, LEVY_SIGMA, count)
    v = rng.normal(0, 1, count)
    return (u / np.abs(v) ** (1 / LEVY_BETA)).tolist()


def best_of(nests):
    return min(nests, key=lambda nest: nest.mse)


class CuckooPainter:
    def __init__(self, target, palette, config=SearchConfig()):
        self.config = config
        self.target = np.asarray(target, dtype=np.uint8)
        self.palette = np.asarray(palette, dtype=np.uint8)
        self.target_f = self.target.astype(float)
        self.palette_f = self.palette.astype(float)
        self.height, self.width = self.target.shape[:2]
        self.rng = np.random.default_rng(config.seed)

        self.canvas = np.full_like(self.target, 255)
        self.strokes = []
        self.evaluations = 0
        self.seconds = 0.0
        self.last_egg = None

        mse = compute_mse(self.canvas, self.target)
        self.history = [RoundResult(0, mse, compute_psnr(mse), 0, 0, 0.0)]

    @property
    def current_round(self):
        return len(self.history) - 1

    @property
    def is_finished(self):
        return self.current_round >= self.config.rounds

    def step(self):
        """Run one round: search for a shape and paint it if it helps."""
        if self.is_finished:
            return

        start = time.perf_counter()
        self.measure_error()
        best = self.search()
        mse = self.history[-1].mse
        if best.mse < mse:
            self.paint(best)
            mse = best.mse
        self.seconds += time.perf_counter() - start

        self.history.append(RoundResult(
            round=self.current_round + 1,
            mse=mse,
            psnr=compute_psnr(mse),
            shapes=len(self.strokes),
            evaluations=self.evaluations,
            seconds=self.seconds,
        ))

    def measure_error(self):
        """Compare the canvas with the target before the search starts."""
        self.radius = self.max_radius()
        self.pixel_error = ((self.canvas - self.target_f) ** 2).sum(axis=2)
        self.total_error = self.pixel_error.sum()

        weights = self.pixel_error.ravel()
        self.center_weights = np.cumsum(weights + 0.1 * weights.mean() + 1e-8)

    def max_radius(self):
        """Go from big shapes to small ones, based on how much of the run is done."""
        progress = self.current_round / self.config.rounds
        size = FIRST_RADIUS * (LAST_RADIUS / FIRST_RADIUS) ** progress
        return size * max(self.height, self.width)

    def search(self):
        """Run Cuckoo Search and return the best nest."""
        n = self.config.num_nests
        generations = self.config.generations_per_round
        nests = [self.random_nest() for _ in range(n)]

        for generation in range(generations):
            step_size = self.config.levy_scale
            if self.config.shrink_steps:
                step_size *= 1 - generation / generations

            for _ in range(n):
                egg = self.lay_egg(self.pick_parent(nests), step_size)
                host = self.rng.integers(n)
                if egg.mse < nests[host].mse:
                    nests[host] = egg
            self.abandon_worst(nests)

        self.last_egg = egg
        return best_of(nests)

    def pick_parent(self, nests):
        """Use the best nest for some eggs and a random nest for the others."""
        if self.rng.random() < self.config.best_parent_rate:
            return best_of(nests)
        return nests[self.rng.integers(len(nests))]

    def random_nest(self):
        """Build a nest with a random shape, centered where the error is high."""
        rng = self.rng
        kind = self.config.shape_family
        if kind == "Mixed":
            kind = SHAPE_NAMES[rng.integers(len(SHAPE_NAMES))]

        pick = np.searchsorted(self.center_weights, rng.random() * self.center_weights[-1], side="right")
        y, x = divmod(min(int(pick), self.height * self.width - 1), self.width)

        return self.evaluate(Shape(
            kind=kind,
            x=float(x),
            y=float(y),
            rx=0.51 + self.radius * rng.random() ** 2,
            ry=0.51 + self.radius * rng.random() ** 2,
            angle=rng.random() * 2 * math.pi,
            alpha=0.38 + 0.62 * rng.random() if self.config.translucent else 1.0,
        ))

    def lay_egg(self, parent, step_size):
        """Copy the parent's shape and change it with a Levy flight."""
        shape = parent.shape
        dx, dy, wider, taller, turn, fade = levy_steps(self.rng, 6)
        reach = step_size * max(0.6, 0.24 * self.radius)

        return self.evaluate(Shape(
            kind=shape.kind,
            x=clamp(shape.x + reach * dx, 0.0, self.width - 1.0),
            y=clamp(shape.y + reach * dy, 0.0, self.height - 1.0),
            rx=clamp(shape.rx + 0.6 * reach * wider, 0.51, self.radius + 1),
            ry=clamp(shape.ry + 0.6 * reach * taller, 0.51, self.radius + 1),
            angle=(shape.angle + 0.27 * step_size * turn) % (2 * math.pi),
            alpha=clamp(shape.alpha + 0.13 * step_size * fade, 0.18, 1.0) if self.config.translucent else 1.0,
        ))

    def abandon_worst(self, nests):
        """Replace the worst nests with new random ones."""
        nests.sort(key=lambda nest: nest.mse)
        for i in range(len(nests) - self.config.nests_abandoned, len(nests)):
            nests[i] = self.random_nest()

    def evaluate(self, shape):
        """Pick the best palette color for a shape and compute the error it would leave."""
        self.evaluations += 1
        area, mask = shape_mask(shape, self.height, self.width)
        before = self.canvas[area][mask]
        wanted = self.target_f[area][mask]
        if len(before) == 0:
            return Nest(shape, self.palette_f[0], self.history[-1].mse)

        ideal = (before + (wanted - before) / shape.alpha).mean(axis=0)
        color = self.palette_f[((self.palette_f - ideal) ** 2).sum(axis=1).argmin()]
        after = blend(before, color, shape.alpha)

        old_error = self.pixel_error[area][mask].sum()
        new_error = ((after - wanted) ** 2).sum()
        mse = (self.total_error - old_error + new_error) / self.target.size
        return Nest(shape, color, float(mse))

    def paint(self, nest):
        paint_shape(self.canvas, nest.shape, nest.color)
        self.strokes.append(nest)

    def canvas_at(self, round_number):
        """Return the canvas as it looked after the given round."""
        if round_number == self.current_round:
            return self.canvas
        canvas = np.full_like(self.target, 255)
        for nest in self.strokes[:self.history[round_number].shapes]:
            paint_shape(canvas, nest.shape, nest.color)
        return canvas
