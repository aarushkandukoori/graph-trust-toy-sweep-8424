"""Figure for the toy graph-trust sweep (toy illustration on synthetic data).

Uses matplotlib with the Agg backend when it is installed. If it is not,
the small standard-library PNG writer in png_fallback.py draws a plain
version of the same figure, so the demo always finishes without installs.
"""

import math

from png_fallback import Canvas

WIDTH_IN, HEIGHT_IN, DPI = 7.5, 3.75, 120
LINESTYLES = ["-", "--", ":"]
MARKERS = ["o", "s", "^"]
DASHES = [None, (7, 4), (2, 3)]


def _load_pyplot():
    """Return pyplot on the Agg backend, or None if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def make_figure(path, alphas, panels, suptitle, xlabel, ylabel):
    """Draw side-by-side line panels and save to path. Returns the backend."""
    lows = [min(ys) for p in panels for _, ys in p["series"]]
    ylo = min(0.4, math.floor(min(lows) * 10.0) / 10.0)
    plt = _load_pyplot()
    if plt is not None:
        try:
            _draw_mpl(plt, path, alphas, panels, suptitle, xlabel, ylabel, ylo)
            return "matplotlib"
        except Exception:
            pass
    _draw_fallback(path, alphas, panels, suptitle, xlabel, ylabel, ylo)
    return "stdlib-png"


def _draw_mpl(plt, path, alphas, panels, suptitle, xlabel, ylabel, ylo):
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH_IN, HEIGHT_IN),
                             dpi=DPI, sharey=True)
    for ax, panel in zip(axes, panels):
        ax.axhline(0.5, color="0.6", linewidth=0.8)
        for idx, (label, ys) in enumerate(panel["series"]):
            ax.plot(alphas, ys, color="black", linestyle=LINESTYLES[idx % 3],
                    marker=MARKERS[idx % 3], markerfacecolor="white",
                    markersize=5, linewidth=1.4, label=label)
        marks = panel.get("marks", [])
        if marks:
            ax.plot([m[0] for m in marks], [m[1] for m in marks],
                    linestyle="none", marker="*", markersize=11,
                    color="black", label=panel.get("mark_label", "best"))
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(ylo, 1.01)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(panel["title"], fontsize=9)
        ax.grid(True, color="0.85", linewidth=0.6)
        ax.legend(fontsize=7, loc="lower right", frameon=True)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel(ylabel, fontsize=9)
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _draw_fallback(path, alphas, panels, suptitle, xlabel, ylabel, ylo):
    width, height = int(WIDTH_IN * DPI), int(HEIGHT_IN * DPI)
    cv = Canvas(width, height)
    cv.text((width - cv.text_width(suptitle, 2)) // 2, 6, suptitle, scale=2)
    pw = width // len(panels)
    yhi = 1.0
    for p, panel in enumerate(panels):
        x0, x1 = p * pw + 60, p * pw + pw - 15
        y0, y1 = 48, height - 50

        def px(a, x0=x0, x1=x1):
            return int(round(x0 + a * (x1 - x0)))

        def py(v, y0=y0, y1=y1):
            return int(round(y1 - (v - ylo) / (yhi - ylo) * (y1 - y0)))

        # Grid, ticks and labels.
        for t in range(int(round((yhi - ylo) * 10)) + 1):
            v = ylo + 0.1 * t
            yy = py(v)
            cv.line(x0, yy, x1, yy, color=215, dash=(2, 3))
            lab = "%.1f" % v
            cv.text(x0 - 6 - cv.text_width(lab), yy - 3, lab)
        for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            xx = px(a)
            cv.line(xx, y1, xx, y1 + 4)
            lab = "%.1f" % a
            cv.text(xx - cv.text_width(lab) // 2, y1 + 8, lab)
        cv.line(x0, py(0.5), x1, py(0.5), color=150)
        cv.rect(x0, y0, x1, y1)
        title = panel["title"]
        cv.text((x0 + x1 - cv.text_width(title)) // 2, 30, title)
        cv.text((x0 + x1 - cv.text_width(xlabel)) // 2, y1 + 22, xlabel)
        if p == 0:
            cv.text_vertical(p * pw + 8, (y0 + y1) // 2 - 9 * len(ylabel) // 2,
                             ylabel.upper())

        # Curves.
        for idx, (_, ys) in enumerate(panel["series"]):
            pts = [(px(a), py(v)) for a, v in zip(alphas, ys)]
            phase = 0
            for (ax_, ay), (bx, by) in zip(pts, pts[1:]):
                phase = cv.line(ax_, ay, bx, by, width=2,
                                dash=DASHES[idx % 3], phase=phase)
            for qx, qy in pts:
                cv.marker(qx, qy, idx % 3)
        marks = panel.get("marks", [])
        for mx, my in marks:
            cv.marker(px(mx), py(my), 3)

        # Legend in the lower right corner.
        rows = [(lab, idx) for idx, (lab, _) in enumerate(panel["series"])]
        if marks:
            rows.append((panel.get("mark_label", "best"), -1))
        lw = 40 + max(cv.text_width(r[0]) for r in rows)
        lx = x1 - lw - 6
        ly = y1 - 10 - 13 * len(rows)
        cv.fill_rect(lx - 4, ly - 4, lx + lw, ly + 13 * len(rows), 255)
        cv.rect(lx - 4, ly - 4, lx + lw, ly + 13 * len(rows), 120)
        for r, (lab, kind) in enumerate(rows):
            yy = ly + 13 * r + 4
            if kind < 0:
                cv.marker(lx + 12, yy, 3)
            else:
                cv.line(lx, yy, lx + 24, yy, width=2, dash=DASHES[kind % 3])
                cv.marker(lx + 12, yy, kind % 3)
            cv.text(lx + 32, yy - 3, lab)
    cv.save(path, dpi=DPI)
