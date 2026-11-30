import os

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from examples.plotting import plot_counts, plot_side_by_side


def assert_image_written(path):
    assert os.path.isfile(path)
    assert os.path.getsize(path) > 0


def test_plot_counts_with_dict(tmp_path):
    counts = {"00": 503, "11": 497}
    path = plot_counts(counts, "Bell state", "counts.png",
                       xlabels=["00", "01", "10", "11"], output_dir=tmp_path)
    assert path == os.path.join(tmp_path, "counts.png")
    assert_image_written(path)


def test_plot_counts_with_probabilities(tmp_path):
    probabilities = np.array([0.25, 0.0, 0.5, 0.25])
    path = plot_counts(probabilities, "Probabilities", "probabilities.png",
                       ylabel="Probability", output_dir=tmp_path)
    assert_image_written(path)


def test_plot_side_by_side(tmp_path):
    output_dir = tmp_path / "new_folder"
    path = plot_side_by_side(({0: 3, 2: 1}, "Before"), ({1: 4}, "After"), "pair.png",
                             xlabels=range(4), output_dir=output_dir)
    assert_image_written(path)
