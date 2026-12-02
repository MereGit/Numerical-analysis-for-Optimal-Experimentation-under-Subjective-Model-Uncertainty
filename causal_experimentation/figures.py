"""Publication figures (PNG at 300 dpi and PDF) built from the exported tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import ternary as tx  # noqa: E402

# ---------------------------------------------------------------- palette
# Categorical slots in fixed order (validated reference palette); neutral grey
# is reserved for "no experimentation" / "do not invest".
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
NEUTRAL = "#c4c3be"
OTHER = "#52514e"
# Single-hue blue ramp with monotone lightness (perceptually ordered sequential scale)
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQUENTIAL = LinearSegmentedColormap.from_list("blue_sequential", BLUE_RAMP)
DISCRETE_SCALE = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = LinearSegmentedColormap.from_list(
    "red_grey_blue", ["#7d1f1f", "#c43a3a", "#ec9a97", "#f0efec", "#9ec5f4", "#2a78d6", "#0d366b"])
ZERO_TOL = 1e-12
# Global text scale: every font size below goes through fs().  1.0 reproduces the
# original sizes; 1.5 gives roughly 8-10 pt text when a figure is scaled to a
# 6.3 in (16 cm) text width.  Layout margins grow with it.
FONT_SCALE = 1.5


def fs(size: float) -> float:
    return size * FONT_SCALE

PANEL_RATIO = 0.81   # height / width of one ternary panel (matches the axes limits in ternary.py)

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": fs(9),
    "axes.titlesize": fs(9.5),
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

STRATEGY_COLORS = {0: NEUTRAL, 1: CATEGORICAL[3], 2: CATEGORICAL[2], 3: CATEGORICAL[0], 4: CATEGORICAL[1]}
STRATEGY_LABELS = ["Do not invest", "Invest without intervention", "Invest with intervention on X1",
                   "Invest with intervention on X2", "Invest with intervention on both"]


# ---------------------------------------------------------------- layout
class Layout:
    """Explicit panel geometry (inches), so equal-aspect triangles leave no dead space."""

    def __init__(self, nrows, ncols, panel=2.3, top=0.62, bottom=0.95, left=0.42, right=0.12,
                 hgap=0.06, vgap=0.22):
        self.nrows, self.ncols, self.panel = nrows, ncols, panel
        top, bottom, left = top * FONT_SCALE, bottom * FONT_SCALE ** 0.5, left * FONT_SCALE ** 0.5
        vgap = vgap * FONT_SCALE
        self.ph = panel * PANEL_RATIO
        self.W = left + ncols * panel + (ncols - 1) * hgap + right
        self.H = top + nrows * self.ph + (nrows - 1) * vgap + bottom
        self.left, self.top, self.bottom, self.hgap, self.vgap = left, top, bottom, hgap, vgap
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.axes = np.empty((nrows, ncols), dtype=object)
        for r in range(nrows):
            for c in range(ncols):
                x0 = left + c * (panel + hgap)
                y0 = self.row_bottom(r)
                self.axes[r, c] = self.fig.add_axes([x0 / self.W, y0 / self.H, panel / self.W, self.ph / self.H])

    def row_bottom(self, r) -> float:
        return self.H - self.top - (r + 1) * self.ph - r * self.vgap

    def cax(self, col0=0, col1=None, y=0.6, height=0.09, shrink=0.12, scale_y=True):
        """Horizontal colorbar axes under columns col0..col1, y inches above the figure bottom
        (y is scaled with the text unless scale_y is False)."""
        if scale_y:
            y = y * FONT_SCALE ** 0.5
        col1 = self.ncols - 1 if col1 is None else col1
        x0 = self.left + col0 * (self.panel + self.hgap)
        width = self.left + col1 * (self.panel + self.hgap) + self.panel - x0
        return self.fig.add_axes([(x0 + shrink * width) / self.W, y / self.H,
                                  (1 - 2 * shrink) * width / self.W, height / self.H])

    def row_label(self, r, text, fontsize=fs(9)):
        y = (self.row_bottom(r) + 0.5 * self.ph) / self.H
        self.fig.text(0.16 / self.W, y, text, rotation=90, ha="center", va="center", fontsize=fontsize)

    def title(self, text, fontsize=fs(10.5)):
        self.fig.text(0.5, 1 - 0.1 / self.H, text, ha="center", va="top", fontsize=fontsize)


def _colorbar(fig, mappable, cax, label, ticks=None):
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_label(label, fontsize=fs(8))
    cb.ax.tick_params(labelsize=fs(7), width=0.5, length=2.5)
    cb.outline.set_linewidth(0.5)
    return cb


def _range(values, floor=None):
    v = np.asarray(values, float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if floor is not None:
        lo = min(lo, floor)
    if hi - lo <= ZERO_TOL:
        hi = lo + (abs(lo) * 0.1 if lo else 1.0)
    return lo, hi


class FigureContext:
    def __init__(self, tables: dict, cache, space, cal, out: Path):
        self.cache, self.space, self.cal, self.out = cache, space, cal, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.opt = tables["optimal_allocations"].sort_values(["experiment_budget", "prior_id"])
        self.uni = tables["uniform_benchmark"]
        self.prior = tables["prior_grid"].sort_values("prior_id")
        self.budgets = sorted(self.opt["experiment_budget"].unique())
        self.by_budget = {b: g.reset_index(drop=True) for b, g in self.opt.groupby("experiment_budget")}
        self.low = cal.fl("min_weight")
        self.step = tx.lattice_step(cal.G, self.low)
        self.n_priors = len(self.prior)
        self.rel = [f"n_{r}" for r in space.relationship_names]
        self.paths: list[Path] = []
        self.uniform_w = self.uni[["w1", "w2", "w3"]].iloc[0].to_numpy(dtype=float)

    def w(self, df) -> np.ndarray:
        return df[["w1", "w2", "w3"]].to_numpy(dtype=float)

    def panel(self, ax, df, *, values=None, colors=None, cmap=None, norm=None, small=False, ticks=True):
        tx.setup_axes(ax, self.low, fontsize=fs(7.0) if small else fs(8.5), tick_labels=ticks,
                      axis_titles=("$w_1$", "$w_2$", "$w_3$"))
        coll = tx.cells(ax, self.w(df), self.step, self.low, values=values, colors=colors, cmap=cmap, norm=norm)
        tx.mark_point(ax, self.uniform_w, size=14 if small else 20)
        return coll

    def note(self, fig, extra: str = "", y_in: float = 0.06):
        text = (r"Vertices: T1 = $\theta_1$ (T1, h5), T3 = $\theta_2$ (T3, h3), T6 = $\theta_3$ (T6, h67); "
                r"$w_i$ = prior weight within the initial consideration set. "
                f"Blank band: excluded priors (min $w_i$ < {self.low:g}). "
                f"○ uniform prior. {self.n_priors} grid priors drawn as nearest-neighbour cells, no interpolation.")
        if extra:
            text += " " + extra
        fig.text(0.5, y_in / fig.get_figheight(), text, ha="center", va="bottom", fontsize=6.3 * FONT_SCALE ** 0.6,
                 color=tx.INK_SECONDARY, wrap=True)

    def save(self, fig, stem: str):
        for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
            path = self.out / f"{stem}.{ext}"
            fig.savefig(path, **kw)
            self.paths.append(path)
        plt.close(fig)

    @staticmethod
    def budget_label(b) -> str:
        return rf"Budget $\omega_E$ = {b:.2f}"

    def zero_annotation(self, ax, values):
        if np.all(np.abs(np.asarray(values, float)) <= ZERO_TOL):
            ax.text(0.5, 0.16, f"identically 0 at all\n{len(values)} grid priors", ha="center", va="center",
                    fontsize=fs(7.5), color=tx.INK, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c3c2b7", lw=0.5))

    def allocation_description(self, a: int) -> str:
        n = self.cache.alloc_array[a]
        if n.sum() == 0:
            return "no experimentation"
        parts = [f"{n[0]} observational draw{'s' if n[0] > 1 else ''}"] if n[0] else []
        parts += [f"{i}→{j} at scale {k}" for (i, j), k in zip(self.space.relationships, n[1:]) if k]
        return ", ".join(parts)


def _value_norm(c: FigureContext):
    _, hi = _range(c.opt["net_value_of_experimentation"], floor=0.0)
    return Normalize(0.0, hi)


def _panel_grid(c, cols, titles, norms, cmaps, suptitle, *, panel=2.4, shared_cbar=None, cbar_labels=None,
                ticks=None, top=0.62):
    """Rows = budgets, columns = outcomes; one colorbar per column or one shared colorbar."""
    lay = Layout(len(c.budgets), len(cols), panel=panel, top=top, bottom=1.1)
    colls = [None] * len(cols)
    for r, b in enumerate(c.budgets):
        df = c.by_budget[b]
        for k, col in enumerate(cols):
            ax = lay.axes[r, k]
            colls[k] = c.panel(ax, df, values=df[col], cmap=cmaps[k], norm=norms[k], small=True,
                               ticks=(k == 0))
            if r == 0:
                ax.set_title(titles[k], pad=1, fontsize=fs(9))
        lay.row_label(r, c.budget_label(b))
    if shared_cbar is not None:
        _colorbar(lay.fig, colls[0], lay.cax(y=0.66, shrink=0.25 if len(cols) > 3 else 0.12),
                  shared_cbar, ticks=ticks)
    else:
        for k in range(len(cols)):
            _colorbar(lay.fig, colls[k], lay.cax(k, k, y=0.66), cbar_labels[k])
    lay.title(suptitle)
    c.note(lay.fig)
    return lay


# ---------------------------------------------------------------- figures
def fig_optimal_allocation(c: FigureContext) -> int:
    zero = c.cache.zero_index
    distinct = sorted(set(c.opt["allocation_id"]))
    nonzero = [a for a in distinct if a != zero]
    shown = nonzero if len(nonzero) <= len(CATEGORICAL) else nonzero[:len(CATEGORICAL) - 1]
    rest = [a for a in nonzero if a not in shown]
    color = {zero: NEUTRAL, **{a: CATEGORICAL[k] for k, a in enumerate(shown)}}
    n_items = (zero in distinct) + len(shown) + bool(rest) + 1
    lay = Layout(1, len(c.budgets), panel=3.4, top=0.55, bottom=0.55 + 0.2 * (n_items + 1), hgap=0.15)
    for ax, b in zip(lay.axes[0], c.budgets):
        df = c.by_budget[b]
        c.panel(ax, df, colors=[color.get(a, OTHER) for a in df["allocation_id"]])
        ax.set_title(c.budget_label(b), pad=1)
    counts = {b: c.by_budget[b]["allocation_id"].value_counts() for b in c.budgets}
    handles, labels = [], []
    for a in ([zero] if zero in distinct else []) + shown:
        vec = "(" + ", ".join(str(int(x)) for x in c.cache.alloc_array[a]) + ")"
        cnt = " | ".join(str(int(counts[b].get(a, 0))) for b in c.budgets)
        handles.append(Patch(facecolor=color[a], edgecolor="none"))
        labels.append(f"{vec}   {c.allocation_description(a)}   [{cnt}]")
    if rest:
        handles.append(Patch(facecolor=OTHER, edgecolor="none"))
        labels.append(f"{len(rest)} other allocations (see the grouped figure)")
    handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=tx.INK, ms=5))
    labels.append("uniform prior (1/3, 1/3, 1/3)")
    lay.fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, (lay.bottom - 0.08) / lay.H),
                   fontsize=fs(7.5), frameon=False, handlelength=1.4, alignment="left", title_fontsize=fs(8),
                   title=r"Optimal allocation $(n_o, n_{12}, n_{21}, n_{1D}, n_{2D})$   "
                         "[grid points at budget " + " | ".join(f"{b:.2f}" for b in c.budgets) + "]")
    lay.title("Optimal experimental allocation over the prior simplex")
    c.note(lay.fig)
    c.save(lay.fig, "optimal_allocation")
    return len(distinct)


def fig_optimal_allocation_grouped(c: FigureContext):
    groups = ["No experimentation", "Observational only", "Interventional only", "Mixed experimentation"]
    gcolor = dict(zip(groups, [NEUTRAL] + CATEGORICAL[:3]))
    lay = Layout(1, len(c.budgets), panel=3.4, top=0.55, bottom=0.95, hgap=0.15)
    for ax, b in zip(lay.axes[0], c.budgets):
        df = c.by_budget[b]
        c.panel(ax, df, colors=[gcolor[c.cache.experiment_type(int(a))] for a in df["allocation_id"]])
        ax.set_title(c.budget_label(b), pad=1)
    lay.fig.legend([Patch(facecolor=gcolor[g], edgecolor="none") for g in groups], groups, loc="upper center",
                   bbox_to_anchor=(0.5, (lay.bottom - 0.08) / lay.H), ncol=4, fontsize=fs(7.5), frameon=False)
    lay.title("Optimal experiment type over the prior simplex (grouped)")
    c.note(lay.fig)
    c.save(lay.fig, "optimal_allocation_grouped")


def fig_scales(c: FigureContext):
    cols = ["n_o"] + c.rel
    titles = [r"$n_o$ (observational)"] + [
        rf"$n_{{{r}}}$ ({i}→{j})" for r, (i, j) in zip(c.space.relationship_names, c.space.relationships)]
    vmax = max(5, int(c.opt[cols].to_numpy().max()))
    levels = DISCRETE_SCALE + [DISCRETE_SCALE[-1]] * max(0, vmax - 5)
    cmap = ListedColormap(levels[:vmax + 1])
    norm = BoundaryNorm(np.arange(-0.5, vmax + 1.5), cmap.N)
    lay = _panel_grid(c, cols, titles, [norm] * len(cols), [cmap] * len(cols),
                      "Optimal experimental scales by experiment", panel=2.1,
                      shared_cbar="Optimal experimental scale (shared discrete scale)",
                      ticks=np.arange(0, vmax + 1))
    c.save(lay.fig, "optimal_experimental_scales")


def fig_expenditure(c: FigureContext):
    cols = ["total_expenditure", "observational_expenditure", "interventional_expenditure"]
    titles = ["Total expenditure", "Observational expenditure", "Interventional expenditure"]
    _, hi = _range(c.opt[cols].to_numpy(), floor=0.0)
    norm = Normalize(0.0, hi)
    lay = _panel_grid(c, cols, titles, [norm] * 3, [SEQUENTIAL] * 3,
                      "Experimentation expenditure at the optimal allocation",
                      shared_cbar="Expenditure at the optimum, million euros (common scale for all panels)")
    c.save(lay.fig, "experimentation_expenditure")


def fig_value(c: FigureContext):
    norm = _value_norm(c)
    lay = Layout(1, len(c.budgets), panel=3.4, top=0.55, bottom=1.1, hgap=0.15)
    for ax, b in zip(lay.axes[0], c.budgets):
        df = c.by_budget[b]
        coll = c.panel(ax, df, values=df["net_value_of_experimentation"], cmap=SEQUENTIAL, norm=norm)
        ax.set_title(c.budget_label(b), pad=1)
    _colorbar(lay.fig, coll, lay.cax(y=0.66, shrink=0.15),
              r"$V^*(\mu,\omega_E) - V(\mu, 0)$, million euros (shared scale)")
    lay.title("Net value of optimal experimentation relative to immediate decision")
    c.note(lay.fig)
    c.save(lay.fig, "experimentation_value")


def fig_reconsideration(c: FigureContext):
    cols = ["probability_reconsideration", "expected_consideration_set_size", "probability_model_exclusion"]
    titles = ["Probability of reconsideration", "Expected posterior\nconsideration-set size",
              "Probability of excluding an\ninitially considered model"]
    lo, hi = _range(c.opt[cols[1]])
    lay = _panel_grid(c, cols, titles, [Normalize(0, 1), Normalize(lo, hi), Normalize(0, 1)], [SEQUENTIAL] * 3,
                      "Endogenous model reconsideration at the optimal allocation",
                      cbar_labels=["Probability", "Number of models", "Probability"], top=0.78)
    c.save(lay.fig, "model_reconsideration")


def fig_strategic(c: FigureContext):
    cols = ["probability_investment", "probability_strategy_change", "net_value_of_experimentation"]
    titles = ["Probability of investment", "Probability of\nchanging strategy", "Net value of\nexperimentation"]
    lay = _panel_grid(c, cols, titles, [Normalize(0, 1), Normalize(0, 1), _value_norm(c)], [SEQUENTIAL] * 3,
                      "Strategic response to optimal experimentation",
                      cbar_labels=["Probability", "Probability", "Million euros"], top=0.78)
    c.save(lay.fig, "strategic_response")


def fig_baseline(c: FigureContext):
    df = c.prior
    strat = df["baseline_optimal_strategy"].astype(int)
    lay = Layout(1, 1, panel=4.0, top=0.45, bottom=2.1, left=0.15, right=0.15)
    c.panel(lay.axes[0, 0], df, colors=[STRATEGY_COLORS[s] for s in strat])
    counts = strat.value_counts()
    handles = [Patch(facecolor=STRATEGY_COLORS[s], edgecolor="none") for s in range(5)]
    names = [f"{s}: {STRATEGY_LABELS[s]}   [{int(counts.get(s, 0))} grid points]" for s in range(5)]
    handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=tx.INK, ms=5))
    names.append("uniform prior (1/3, 1/3, 1/3)")
    lay.fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, (lay.bottom - 0.05) / lay.H),
                   fontsize=fs(7.5), frameon=False, title="Optimal strategy without experimentation",
                   title_fontsize=fs(8), alignment="left")
    lay.title("Optimal strategy before experimentation")
    c.note(lay.fig, extra="Exact strategy ties: investing is preferred to not investing; among interventions, none > X1 > X2 > both.")
    c.save(lay.fig, "baseline_strategy")


def fig_budget_differences(c: FigureContext):
    if len(c.budgets) < 2:
        return
    lo_b, hi_b = c.budgets[0], c.budgets[-1]
    a, b = c.by_budget[lo_b], c.by_budget[hi_b]
    if not (a["prior_id"].to_numpy() == b["prior_id"].to_numpy()).all():
        raise AssertionError("budget tables are not aligned by prior")
    diffs = [
        (b["optimal_value"] - a["optimal_value"],
         r"$V^*(\mu,%.2f) - V^*(\mu,%.2f)$" % (hi_b, lo_b), "Million euros", "value"),
        (b["n_o"] - a["n_o"],
         r"$n_o^*(\mu,%.2f) - n_o^*(\mu,%.2f)$" % (hi_b, lo_b), r"Difference in $n_o$", "int"),
        (b[c.rel].sum(axis=1) - a[c.rel].sum(axis=1),
         r"$\sum_{ij} n_{ij}^*(\mu,%.2f) - \sum_{ij} n_{ij}^*(\mu,%.2f)$" % (hi_b, lo_b),
         "Difference in total interventional scale", "int"),
        (b["probability_reconsideration"] - a["probability_reconsideration"],
         "Difference in probability of reconsideration", "Difference in probability", "cont")]
    lay = Layout(2, 2, panel=3.1, top=0.55, bottom=1.05, vgap=0.95, hgap=0.25)
    for k, (vals, title, cblabel, kind) in enumerate(diffs):
        r, col = divmod(k, 2)
        ax = lay.axes[r, col]
        vals = vals.to_numpy(dtype=float)
        ticks = None
        if kind == "value":
            if (vals < -c.cal.tol).any():
                raise AssertionError("optimised value decreases with the budget")
            norm, cmap = Normalize(0, max(float(vals.max()), 1e-3)), SEQUENTIAL
        elif kind == "int":
            m = max(1, int(np.abs(vals).max()))
            cmap = DIVERGING.resampled(2 * m + 1)
            norm, ticks = BoundaryNorm(np.arange(-m - 0.5, m + 1.5), cmap.N), np.arange(-m, m + 1)
        else:
            m = max(float(np.abs(vals).max()), 0.05)
            cmap, norm = DIVERGING, Normalize(-m, m)
        coll = c.panel(ax, a, values=vals, cmap=cmap, norm=norm, small=True)
        ax.set_title(title, pad=1, fontsize=fs(9))
        c.zero_annotation(ax, vals)
        _colorbar(lay.fig, coll, lay.cax(col, col, y=lay.row_bottom(r) - 0.42, shrink=0.15, scale_y=False), cblabel, ticks=ticks)
    lay.title(f"Budget comparative statics: $\\omega_E$ = {hi_b:.2f} versus {lo_b:.2f}")
    c.note(lay.fig, extra="The value difference uses a sequential scale from 0 (non-negative by construction); "
                          "the other differences use diverging scales centred at 0.")
    c.save(lay.fig, "budget_comparative_statics")


# ---------------------------------------------------------------- observational learning
def _line_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color("#52514e")
    ax.grid(True, color="#e1e0d9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=fs(7.5), width=0.5, length=2.5, color="#52514e")


def _representative(learn: pd.DataFrame, G: int):
    picks = [("uniform", "Uniform prior (1/3, 1/3, 1/3)")]
    for j, name in (((G, 0, 0), r"$\theta_1$-heavy (0.90, 0.05, 0.05)"),
                    ((0, G, 0), r"$\theta_2$-heavy (0.05, 0.90, 0.05)"),
                    ((0, 0, G), r"$\theta_3$-heavy (0.05, 0.05, 0.90)")):
        hit = learn[(learn["j1"] == j[0]) & (learn["j2"] == j[1]) & (learn["j3"] == j[2])]
        if len(hit):
            picks.append((hit["prior_id"].iloc[0], name))
    return picks


def _learning_lines(ax, learn, col, ylabel, picks, ylim=(0, 1)):
    # Nested strokes (first series thickest, drawn first) keep coinciding series visible.
    widths, sizes = [3.0, 2.2, 1.5, 0.9], [7.5, 6.0, 4.5, 3.2]
    for k, (pid, name) in enumerate(picks):
        d = learn[learn["prior_id"].astype(str) == str(pid)].sort_values("n_o")
        ax.plot(d["n_o"], d[col], color=CATEGORICAL[k], linewidth=widths[k % 4], marker="o",
                markersize=sizes[k % 4], markeredgecolor="white", markeredgewidth=0.6, label=name,
                zorder=3 + k, solid_capstyle="round")
    _line_axes(ax)
    ax.set_xlabel("Observational scale $n_o$ (ordered draws)", fontsize=fs(8.5))
    ax.set_ylabel(ylabel, fontsize=fs(8.5))
    ax.set_xticks(sorted(learn["n_o"].unique()))
    if ylim:
        ax.set_ylim(*ylim)


def _footnote(fig, text):
    fig.text(0.5, 0.01, text, ha="center", va="bottom", fontsize=6.3 * FONT_SCALE ** 0.6, color=tx.INK_SECONDARY, wrap=True)


def fig_observational_likelihood(c: FigureContext, obs):
    from .models import ASSIGNMENTS
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    mat = obs.base
    norm = Normalize(0, float(mat.max()))
    im = ax.imshow(mat, cmap=SEQUENTIAL, norm=norm, aspect="auto")
    for z in range(mat.shape[0]):
        for k in range(mat.shape[1]):
            v = mat[z, k]
            ax.text(k, z, f"{v:.3f}", ha="center", va="center", fontsize=fs(8),
                    color="white" if norm(v) > 0.55 else tx.INK)
    ti = obs.true_index
    ax.add_patch(plt.Rectangle((ti - 0.5, -0.5), 1, mat.shape[0], fill=False, edgecolor=tx.INK, linewidth=1.8))
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([h + ("\n(true)" if k == ti else "") for k, h in enumerate(obs.parameterizations)],
                       fontsize=fs(8.5))
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([f"z{z}: ({x1}, {x2}, {xd})" for z, (x1, x2, xd) in enumerate(ASSIGNMENTS)], fontsize=fs(8.5))
    ax.set_xlabel("Observational distribution $h$", fontsize=fs(9))
    ax.set_ylabel(r"Observed signal $z = (X_1, X_2, X_D)$", fontsize=fs(9))
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label(r"$L_O[z, h] = P(Z = z \mid h)$  (common scale)", fontsize=fs(8))
    cb.ax.tick_params(labelsize=fs(7), width=0.5, length=2.5)
    cb.outline.set_linewidth(0.5)
    ax.set_title("Fundamental observational likelihood $L_O$ (one draw)", fontsize=fs(10.5), pad=8)
    _footnote(fig, f"Outlined column: true observational distribution {obs.true_parameterization}, used only for "
                   "objective learning diagnostics. Every column sums to one and all entries are strictly "
                   "positive, so one draw never rules out a distribution.")
    fig.subplots_adjust(left=0.24, right=0.9, top=0.9, bottom=0.24)
    c.save(fig, "observational_likelihood_heatmap")


def fig_observational_learning(c: FigureContext, learn: pd.DataFrame, true_h: str):
    picks = _representative(learn, c.cal.G)
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    _learning_lines(ax, learn, f"expected_posterior_{true_h}", f"Expected posterior probability of {true_h}", picks)
    ax.legend(fontsize=fs(7.5), frameon=False, loc="upper left")
    ax.set_title(f"Learning the true observational distribution ({true_h}) from ordered draws",
                 fontsize=fs(10.5), pad=8)
    _footnote(fig, f"Expectations over ordered sequences drawn from the true distribution {true_h}; beliefs are "
                   "the DM's subjective posteriors over all 38 models, aggregated to parameterisations. "
                   "n_o = 0 shows the prior probability.")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.9, bottom=0.24)
    c.save(fig, "observational_learning")


def fig_observational_entropy(c: FigureContext, learn: pd.DataFrame):
    picks = _representative(learn, c.cal.G)
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    _learning_lines(ax, learn, "normalized_expected_posterior_entropy",
                    "Expected posterior entropy over $h$ / log 6", picks)
    ax.legend(fontsize=fs(7.5), frameon=False, loc="lower left")
    ax.set_title("Expected posterior entropy over the six observational distributions", fontsize=fs(10.5), pad=8)
    _footnote(fig, "Signals weighted by the true observational distribution; entropy of the DM's posterior over "
                   "parameterisations, normalised by its maximum log 6. n_o = 0 shows the prior entropy.")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.9, bottom=0.24)
    c.save(fig, "observational_posterior_entropy")


def fig_identification(c: FigureContext, learn: pd.DataFrame, true_h: str):
    picks = _representative(learn, c.cal.G)
    cols = [(f"probability_{true_h}_highest_posterior", f"P({true_h} is the posterior mode)"),
            (f"probability_{true_h}_posterior_above_half", f"P(posterior of {true_h} > 1/2)"),
            (f"probability_{true_h}_model_considered", f"P(some {true_h} model considered)")]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 5.6))
    for ax, (col, title) in zip(axes, cols):
        _learning_lines(ax, learn, col, "Probability (true distribution)", picks, ylim=(-0.02, 1.02))
        ax.set_title(title, fontsize=fs(9.5))
    axes[1].set_ylabel("")
    axes[2].set_ylabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=fs(7.5), frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.suptitle(f"Identification of the true observational distribution {true_h}", fontsize=fs(10.5), y=0.99)
    _footnote(fig, f"Mode: {true_h} must strictly exceed every other parameterisation (ties go to the earlier h in "
                   "the order h0, h3, h4, h5, h2D, h67). Thresholds are strict and resolved exactly. The true "
                   f"distribution does not identify a causal theory: {true_h} is admissible under T0, T1, T2, T6 and T7.")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.34, wspace=0.28)
    c.save(fig, "true_parameterization_identification")


def fig_theory_reconsideration(c: FigureContext, pl: pd.DataFrame, theories: list):
    grid = pl[pl["prior_id"].astype(str) != "uniform"].copy()
    grid["prior_id"] = grid["prior_id"].astype(int)
    lay = Layout(len(c.budgets), len(theories), panel=2.1, top=0.62, bottom=1.1)
    norm = Normalize(0, 1)
    coll = None
    for r, b in enumerate(c.budgets):
        df = grid[np.isclose(grid["experiment_budget"], b)].sort_values("prior_id").reset_index(drop=True)
        for k, t in enumerate(theories):
            ax = lay.axes[r, k]
            coll = c.panel(ax, df, values=df[f"P_reconsider_theory_{t}"], cmap=SEQUENTIAL, norm=norm,
                           small=True, ticks=(k == 0))
            if r == 0:
                ax.set_title(f"Theory {t}", pad=1, fontsize=fs(9))
        lay.row_label(r, c.budget_label(b))
    _colorbar(lay.fig, coll, lay.cax(y=0.66, shrink=0.25),
              "Probability that the initially excluded theory is reconsidered (union over its models)")
    lay.title("Reconsideration of initially excluded causal theories at the optimal allocation")
    c.note(lay.fig)
    c.save(lay.fig, "theory_reconsideration")


def _fade(hex_color: str, amount: float = 0.72) -> tuple:
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(hex_color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def fig_contingent_strategy(c: FigureContext, cont: pd.DataFrame):
    """Optimal strategy before experimentation and after each test result."""
    grid = cont[cont["prior_id"].astype(str) != "uniform"].copy()
    grid["prior_id"] = grid["prior_id"].astype(int)
    by_b = {b: g.sort_values("prior_id").reset_index(drop=True)
            for b, g in grid.groupby("experiment_budget")}
    budgets = sorted(by_b)
    keys = ["allocation_id", "strategy_after_y1", "strategy_after_y0"]
    same = all(by_b[b][keys].astype(str).equals(by_b[budgets[0]][keys].astype(str)) for b in budgets)
    rows = [budgets[0]] if same else budgets
    lay = Layout(len(rows), 3, panel=3.0, top=0.62, bottom=1.35, hgap=0.12, left=0.42 if not same else 0.15)
    titles = ["Before experimentation", "After a positive test result ($y = 1$)",
              "After a negative test result ($y = 0$)"]
    for r, b in enumerate(rows):
        df = by_b[b]
        base = df["baseline_strategy"].astype(int).to_numpy()
        tested = (df["design"] == "single interventional test").to_numpy()
        other = (df["design"] == "other (see signal audit)").to_numpy()
        for k in range(3):
            ax = lay.axes[r, k]
            if k == 0:
                cols = [STRATEGY_COLORS[s] for s in base]
            else:
                after = df["strategy_after_y1" if k == 1 else "strategy_after_y0"]
                cols = [OTHER if o else (STRATEGY_COLORS[int(a)] if t else _fade(STRATEGY_COLORS[s]))
                        for s, a, t, o in zip(base, after, tested, other)]
            c.panel(ax, df, colors=cols)
            if r == 0:
                ax.set_title(titles[k], pad=1, fontsize=fs(9.5))
        if not same:
            lay.row_label(r, c.budget_label(b))
    present = sorted(set(grid["baseline_strategy"].astype(int))
                     | set(grid["strategy_after_y1"].dropna().astype(int))
                     | set(grid["strategy_after_y0"].dropna().astype(int)))
    handles = [Patch(facecolor=STRATEGY_COLORS[s], edgecolor="none") for s in present]
    labels = [f"{s}: {STRATEGY_LABELS[s]}" for s in present]
    handles.append(Patch(facecolor=_fade(NEUTRAL), edgecolor="none"))
    labels.append("Faded: no experiment is optimal, baseline strategy kept")
    handles.append(Line2D([], [], marker="o", ls="", mfc="white", mec=tx.INK, ms=5))
    labels.append("uniform prior (1/3, 1/3, 1/3)")
    lay.fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, (lay.bottom - 0.08) / lay.H),
                   ncol=2, fontsize=fs(7.5), frameon=False, handlelength=1.4)
    t = grid[grid["design"] == "single interventional test"]
    bands = "; ".join(f"$n_{{{test[2:]}}}$ = 1 for $w_1$ in [{g['w1'].min():.2f}, {g['w1'].max():.2f}]"
                      for test, g in t.groupby("test"))
    lay.title("Optimal strategy before and after experimentation")
    c.note(lay.fig, extra=("Identical under both budgets. " if same else "") +
           f"Optimal single tests: {bands}. Strategy after each result uses the restricted posterior; "
           "signal probabilities are in results/contingent_strategies.csv.")
    c.save(lay.fig, "contingent_strategy")


def make_all_figures(tables: dict, cache, space, cal, out: Path, obs=None) -> list[Path]:
    with plt.rc_context(STYLE):
        c = FigureContext(tables, cache, space, cal, out)
        n_distinct = fig_optimal_allocation(c)
        if n_distinct > 6:
            fig_optimal_allocation_grouped(c)
        fig_scales(c)
        fig_expenditure(c)
        fig_value(c)
        fig_reconsideration(c)
        fig_strategic(c)
        fig_baseline(c)
        if "contingent_strategies" in tables:
            fig_contingent_strategy(c, tables["contingent_strategies"])
        fig_budget_differences(c)
        if obs is not None:
            fig_observational_likelihood(c, obs)
        if "observational_learning" in tables:
            learn = tables["observational_learning"]
            fig_observational_learning(c, learn, cal.true_parameterization)
            fig_observational_entropy(c, learn)
            fig_identification(c, learn, cal.true_parameterization)
        if "theory_reconsideration_prior_level" in tables:
            fig_theory_reconsideration(c, tables["theory_reconsideration_prior_level"], space.excluded_theories)
    return c.paths
