"""Reusable ternary (barycentric) heat-map utilities built on plain Matplotlib.

Vertices:  T1 at (1/2, sqrt(3)/2)   (w1 = 1)
           T3 at (0, 0)             (w2 = 1)
           T6 at (1, 0)             (w3 = 1)
Cartesian coordinates:  x = w1/2 + w3,   y = (sqrt(3)/2) w1.

Every sampled prior is drawn as its nearest-neighbour cell: the Voronoi cell
of the triangular lattice (a regular hexagon), clipped to the admissible inner
triangle min(w) >= min_weight.  No interpolation is performed, so every
coloured region corresponds to exactly one computed grid value, and nothing is
drawn in the excluded band.

Tick convention (counter-clockwise): w3 ticks on the bottom edge, w1 ticks on
the right edge, w2 ticks on the left edge; each tick continues the grid line
of constant weight that ends at it.
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon

SQ3 = np.sqrt(3.0) / 2.0
# Hexagonal Voronoi cell of a triangular lattice, in units of the lattice step
_HEX = np.array([(1, 1, -2), (-1, 2, -1), (-2, 1, 1), (-1, -1, 2), (1, -2, 1), (2, -1, -1)], float) / 3.0
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#000000"


def to_xy(w) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    return np.stack([0.5 * w[..., 0] + w[..., 2], SQ3 * w[..., 0]], axis=-1)


def inner_triangle(low: float) -> np.ndarray:
    return np.array([[1 - 2 * low, low, low], [low, 1 - 2 * low, low], [low, low, 1 - 2 * low]])


def lattice_step(G: int, low: float) -> float:
    return (1 - 3 * low) / G


def setup_axes(ax, low: float, *, vertex_labels=("T1", "T3", "T6"), tick_labels=True,
               axis_titles=("$w_1$", "$w_2$", "$w_3$"), fontsize=8.0, grid_step=0.1,
               tick_step=0.2):
    """Full simplex outline, excluded band left blank, barycentric grid, ticks."""
    ax.set_aspect("equal")
    ax.axis("off")
    corners = to_xy(np.eye(3))
    ax.add_patch(Polygon(corners, closed=True, facecolor="white", edgecolor="none", zorder=0))

    # Barycentric grid lines (all three families), recessive hairlines on top of the cells
    segs = []
    for t in np.arange(grid_step, 1 - 1e-9, grid_step):
        segs.append(to_xy([[t, 1 - t, 0], [t, 0, 1 - t]]))       # constant w1
        segs.append(to_xy([[1 - t, t, 0], [0, t, 1 - t]]))       # constant w2
        segs.append(to_xy([[0, 1 - t, t], [1 - t, 0, t]]))       # constant w3
    ax.add_collection(LineCollection(segs, colors=GRID, linewidths=0.35, alpha=0.16, zorder=3))
    ax.add_patch(Polygon(corners, closed=True, facecolor="none", edgecolor=INK, linewidth=0.8, zorder=4))
    ax.add_patch(Polygon(to_xy(inner_triangle(low)), closed=True, facecolor="none",
                         edgecolor=INK_SECONDARY, linewidth=0.45, zorder=4))

    # Ticks
    L = 0.025
    ticks = np.arange(tick_step, 1 - 1e-9, tick_step)
    tick_segs = []
    for t in ticks:
        p = to_xy([0, 1 - t, t]); d = np.array([-0.5, -SQ3])          # w3, bottom edge
        tick_segs.append([p, p + L * d])
        if tick_labels:
            ax.text(*(p + 2.1 * L * d), f"{t:.1f}", ha="center", va="top", fontsize=fontsize * 0.8,
                    color=INK_SECONDARY)
        p = to_xy([t, 0, 1 - t]); d = np.array([1.0, 0.0])                   # w1, right edge
        tick_segs.append([p, p + L * d])
        if tick_labels:
            ax.text(*(p + 1.5 * L * d), f"{t:.1f}", ha="left", va="center", fontsize=fontsize * 0.8,
                    color=INK_SECONDARY)
        p = to_xy([1 - t, t, 0]); d = np.array([-0.5, SQ3])           # w2, left edge
        tick_segs.append([p, p + L * d])
        if tick_labels:
            ax.text(*(p + 1.6 * L * d), f"{t:.1f}", ha="right", va="bottom", fontsize=fontsize * 0.8,
                    color=INK_SECONDARY)
    ax.add_collection(LineCollection(tick_segs, colors=INK, linewidths=0.6, zorder=4))

    # Vertex labels
    top, left, right = corners
    ax.text(top[0], top[1] + 0.045, vertex_labels[0], ha="center", va="bottom", fontsize=fontsize * 1.1)
    ax.text(left[0] - 0.035, left[1] - 0.02, vertex_labels[1], ha="right", va="top", fontsize=fontsize * 1.1)
    ax.text(right[0] + 0.035, right[1] - 0.02, vertex_labels[2], ha="left", va="top", fontsize=fontsize * 1.1)

    # Text extent in data units ("em"), so margins follow the font size and panel size.
    width_in = ax.get_position().width * ax.figure.get_figwidth()
    em = fontsize / 72.0 * 1.6 / max(width_in, 0.5)

    # Axis titles along the edges, outside the tick labels
    off = (0.05 + 2.4 * em) if tick_labels else (0.03 + 0.9 * em)
    if axis_titles:
        n_right, n_left = np.array([SQ3, 0.5]), np.array([-SQ3, 0.5])
        ax.text(*(to_xy([0.5, 0, 0.5]) + off * n_right), axis_titles[0], rotation=-60,
                ha="center", va="center", fontsize=fontsize)
        ax.text(*(to_xy([0.5, 0.5, 0]) + off * n_left), axis_titles[1], rotation=60,
                ha="center", va="center", fontsize=fontsize)
        ax.text(*(to_xy([0, 0.5, 0.5]) + np.array([0, -off - 0.01])), axis_titles[2],
                ha="center", va="center", fontsize=fontsize)
    # Limits always leave room for tick labels, so panels with and without them
    # draw triangles of identical size.
    off_full = 0.05 + 2.4 * em
    side = max(off_full + 0.8 * em, 0.035 + 2.2 * em) + 0.02
    ax.set_xlim(-side, 1 + side)
    ax.set_ylim(-(off_full + 0.01 + 0.8 * em), SQ3 + 0.06 + 1.3 * em)


def cells(ax, w, step: float, low: float, *, values=None, cmap=None, norm=None, colors=None):
    """Nearest-neighbour cells clipped to the admissible triangle."""
    w = np.asarray(w, dtype=float)
    polys = to_xy(w[:, None, :] + step * _HEX[None, :, :])
    if colors is not None:
        coll = PolyCollection(polys, facecolors=colors, edgecolors=colors, linewidths=0.3)
    else:
        coll = PolyCollection(polys, array=np.asarray(values, dtype=float), cmap=cmap, norm=norm,
                              edgecolors="face", linewidths=0.3)
    coll.set_zorder(1)
    ax.add_collection(coll)
    clip = Polygon(to_xy(inner_triangle(low)), closed=True, transform=ax.transData)
    coll.set_clip_path(clip)
    return coll


def mark_point(ax, w, *, label=None, fontsize=7.0, size=22):
    x, y = to_xy(w)
    ax.scatter([x], [y], s=size, facecolor="white", edgecolor=INK, linewidth=0.9, zorder=6)
    if label:
        ax.annotate(label, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=fontsize, zorder=6)
