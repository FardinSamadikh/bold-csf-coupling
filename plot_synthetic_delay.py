"""Recreate the README figure and lag-curve CSV using the repository's synthetic run."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coupling import bandpass, lag_curve, summarize
from test_coupling import synthetic


def main():
    tr, bold, csf, keep = synthetic()
    n = int(240 / tr)
    time = np.arange(n) * tr
    bold = bandpass(bold[:n], tr)
    csf = bandpass(csf[:n], tr)
    keep = keep[:n]
    forward = lag_curve(bold, csf, keep, tr)
    reverse = lag_curve(csf, bold, keep, tr)
    first = summarize(forward, tr)["bold"]
    swapped = summarize(reverse, tr)["bold"]
    out = Path(__file__).resolve().parent / "figures"
    out.mkdir(exist_ok=True)
    with (out / "synthetic-lag-curve.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["lag_frames", "lag_seconds", "bold_to_csf_r", "bold_to_csf_pairs",
                         "csf_to_bold_r", "csf_to_bold_pairs"])
        for a, b in zip(forward, reverse):
            writer.writerow([a["lag_frames"], f'{a["lag_s"]:.3f}', f'{a["bold_r"]:.9f}',
                             a["bold_n"], f'{b["bold_r"]:.9f}', b["bold_n"]])

    teal, amber, ink = "#00695d", "#964315", "#243c45"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": ink,
                         "text.color": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#9daeb1", "axes.axisbelow": True})
    fig, (trace, curve) = plt.subplots(2, 1, figsize=(9.2, 7.3))
    fig.subplots_adjust(left=.11, right=.97, top=.78, bottom=.11, hspace=.93)
    fig.text(.11, .94, "Recovering a known BOLD–CSF delay", fontsize=22, weight="semibold")
    fig.text(.11, .89, "Synthetic run  ·  CSF is inverted and delayed by five frames  ·  TR = 0.607 s",
             fontsize=11, color="#466067")

    trace.plot(time, bold, color=teal, lw=2.1, label="BOLD")
    trace.plot(time, csf, color=amber, lw=1.9, ls="--", label="CSF")
    # Shade frame-centered sampling intervals while leaving the traces on their
    # original timeline, as they are during filtering in coupling.py.
    edges = np.flatnonzero(np.diff(np.r_[0, (~keep).astype(int), 0]))
    for index, (start, end) in enumerate(edges.reshape(-1, 2)):
        trace.axvspan((start-.5)*tr, (end-.5)*tr, color="#dce4e6", zorder=0,
                      label="Censored" if index == 0 else None)
    trace.set(xlim=(75, 145), ylim=(-2, 2), xlabel="Time in run (s)", ylabel="Signal (a.u.)")
    trace.set_xticks(np.arange(80, 146, 10))
    trace.set_title("Filtered time courses", loc="left", size=13, weight="semibold", pad=12)
    trace.legend(loc="lower right", bbox_to_anchor=(1.01, 1.02), frameon=False, ncol=3,
                 handlelength=1.8, columnspacing=1.15, fontsize=9)

    for rows, color, style, label, result, label_x in (
        (forward, teal, "-", "BOLD then CSF", first, 5.55),
        (reverse, amber, "--", "Swapped order", swapped, -5.55),
    ):
        curve.plot([r["lag_s"] for r in rows], [r["bold_r"] for r in rows], color=color,
                   lw=2.3, ls=style, label=label)
        x, y = result["lag_s"], result["r"]
        curve.scatter(x, y, color=color, edgecolor="white", linewidth=.9, s=63, zorder=4)
        curve.annotate(f"{x:+.3f} s", xy=(x,y), xytext=(label_x, -.94),
                       ha="center", va="center", color=color, weight="bold", size=10,
                       arrowprops={"arrowstyle": "-", "color": color, "lw": 1})
    curve.axvline(0, color="#8ea1a6", ls=":", lw=1, zorder=0)
    curve.set(xlim=(-10,10), ylim=(-1.13,.85), xlabel="Lag of the second signal (s)",
              ylabel="Pearson r", yticks=[-1,-.5,0,.5])
    curve.set_xticks(np.arange(-10,11,2))
    curve.set_title("Lagged correlation", loc="left", size=13, weight="semibold", pad=12)
    curve.legend(loc="lower right", bbox_to_anchor=(1.01, 1.02), frameon=False, ncol=2,
                 handlelength=2.2, fontsize=9)
    for ax in (trace, curve):
        ax.grid(axis="y", color="#dce4e6", lw=.65)
    fig.savefig(out / "synthetic-delay.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(f'{keep.sum()} of {n} frames retained. Minimum at {first["lag_s"]:+.3f} s '
          f'(r = {first["r"]:.6f}, {first["pairs"]} pairs). '
          f'Swapped minimum at {swapped["lag_s"]:+.3f} s.')


if __name__ == "__main__":
    main()
