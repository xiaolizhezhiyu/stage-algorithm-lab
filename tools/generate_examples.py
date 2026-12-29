"""Generate the three release examples locally, using only synthetic observations."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from stage_lab.engine import TITLES
from stage_lab.examples import base_folder, example_path, generate
from stage_lab.store import open_run, write_run


def generate_examples(destination: Path):
    cv2.setNumThreads(1)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        for mode in TITLES:
            trial, display, _ = generate(mode)
            path = example_path(mode, temp)
            write_run(path, trial, display)
            loaded, recovered, _ = open_run(path)
            if not np.array_equal(loaded.positions, trial.positions, equal_nan=True):
                raise ValueError("样例回读位置不一致。")
            if recovered != display or loaded.sweep != trial.sweep:
                raise ValueError("样例回读参数不一致。")
            path.replace(destination / path.name)
            print(path.name, " · ", len(trial.sweep["axis"]), "档 × 3 组", flush=True)


if __name__ == "__main__":
    generate_examples(base_folder() / "examples")
