"""Compare the search methods: python experiments.py run, then python experiments.py figures"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
from skimage import data
from skimage.metrics import structural_similarity

from cuckoo_search import CuckooPainter, SearchConfig, best_of
from image_utils import extract_palette

RESULTS = Path("paper/results")
PHOTOS = ["coffee", "astronaut", "chelsea", "rocket", "retina"]
METHODS = ["Random search", "Regular CS", "EvoCanvas"]
SEEDS = range(10)
GENERATIONS = [2, 5, 10, 20]
SIZE = 128
WORKERS = 4


class RandomPainter(CuckooPainter):
    """Spends every try on a new random shape and keeps the best one."""

    def search(self):
        return best_of([self.random_nest() for _ in range(self.config.evals_per_round)])


def load_photo(name):
    photo = Image.fromarray(getattr(data, name)())
    photo.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    return np.array(photo)


def make_painter(method, photo, seed, generations=10):
    target = load_photo(photo)
    palette = extract_palette(target, 16)
    settings = dict(seed=seed, generations_per_round=generations)
    if method == "Random search":
        return RandomPainter(target, palette, SearchConfig(**settings))
    if method == "Regular CS":
        settings.update(best_parent_rate=0.0, shrink_steps=False)
    return CuckooPainter(target, palette, SearchConfig(**settings))


def run_one(job):
    photo, seed, generations, method = job
    painter = make_painter(method, photo, seed, generations)
    while not painter.is_finished:
        painter.step()

    if seed == 0 and generations == 10:
        Image.fromarray(painter.canvas).save(RESULTS / f"{photo}_{method.replace(' ', '_')}.png")

    rounds = pd.DataFrame(painter.history)
    rounds["ssim"] = structural_similarity(painter.canvas, painter.target, channel_axis=2)
    return rounds.assign(method=method, photo=photo, seed=seed, generations=generations)


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = list(product(PHOTOS, SEEDS, GENERATIONS, METHODS))
    with ProcessPoolExecutor(WORKERS) as pool:
        rounds = pd.concat(pool.map(run_one, jobs))

    last = rounds[rounds["round"] == rounds["round"].max()]
    goal = last[last.method == "Random search"].groupby(["photo", "generations"]).psnr.mean().rename("goal")
    rounds = rounds.join(goal, on=["photo", "generations"])

    run_id = ["method", "photo", "seed", "generations"]
    reached = rounds[rounds.psnr >= rounds.goal].groupby(run_id)[["round", "evaluations", "seconds"]].first()
    final = last.set_index(run_id)[["mse", "psnr", "ssim", "shapes", "evaluations", "seconds"]]
    final.join(reached.add_prefix("goal_")).to_csv(RESULTS / "runs.csv")

    main_setup = rounds[rounds.generations == 10]
    main_setup.groupby(["method", "round"]).psnr.mean().unstack(0).to_csv(RESULTS / "curves.csv")


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["figures"]:
        from figures import draw_all
        draw_all()
    else:
        print(__doc__)
