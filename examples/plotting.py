"""Bar charts of measurement results for the examples.

Charts are saved to docs/images/ and never shown on screen, so the examples
also run without a display.
"""
import os

import matplotlib.pyplot as plt

IMAGES_DIR = os.path.join("docs", "images")


def draw_bars(ax, data, title, ylabel="Counts", xlabels=None):
    """Draw a bar chart of `data` on the Axes `ax`.

    `data` is either a dict (label -> count) or a sequence of values by index,
    such as the probabilities of a state vector.
    For a dict, the bars follow `xlabels` if given (missing labels get a bar
    of height 0), otherwise the sorted keys.
    For a sequence, the bars are labeled 0, 1, 2, ... unless `xlabels` is given.
    """
    if isinstance(data, dict):
        labels = list(xlabels) if xlabels is not None else sorted(data)
        heights = [data.get(label, 0) for label in labels]
    else:
        heights = list(data)
        labels = list(xlabels) if xlabels is not None else list(range(len(heights)))

    positions = range(len(heights))
    ax.bar(positions, heights, color="tab:blue")
    ax.set_xticks(positions)
    ax.set_xticklabels([str(label) for label in labels])
    ax.set_xlabel("Result")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def save_figure(fig, filename, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_counts(data, title, filename, ylabel="Counts", xlabels=None, output_dir=IMAGES_DIR):
    """Save a bar chart of `data` to `output_dir/filename` and return the path."""
    fig, ax = plt.subplots(figsize=(7, 4))
    draw_bars(ax, data, title, ylabel, xlabels)
    return save_figure(fig, filename, output_dir)


def plot_side_by_side(left, right, filename, ylabel="Counts", xlabels=None, output_dir=IMAGES_DIR):
    """Save two bar charts next to each other, sharing the y-axis.

    `left` and `right` are (data, title) pairs, with data as in `draw_bars`.
    """
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    draw_bars(ax_left, left[0], left[1], ylabel, xlabels)
    draw_bars(ax_right, right[0], right[1], ylabel, xlabels)
    return save_figure(fig, filename, output_dir)
