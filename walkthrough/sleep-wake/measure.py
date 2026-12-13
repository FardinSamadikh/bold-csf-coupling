"""Recompute segment-wise BOLD–CSF coupling in the Fultz et al. Figshare release."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coupling import bandpass, lag_curve

EXPECTED_SHA256 = "faca9563793bf442eed04a46bc18c03b7264d7dfbb15513315d828fb91742d28"
SAMPLE_INTERVAL = 0.2  # The authors interpolated the released signals to this interval.
SIGNALS = {"bold": "BOLD vs. CSF", "negative_derivative": "Negative BOLD derivative vs. CSF"}
GROUPS = {1: ("Sleep", "#16746e"), 2: ("Wake", "#ad542d")}


def measure(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Expected the version 1 Figshare sleepdata.mat file.")
    data = loadmat(path)
    segments = data["alldata"]
    states = data["allstate"].ravel()
    if segments.shape != (221, 450, 3) or not np.isfinite(segments).all():
        raise ValueError("Unexpected segments or missing samples")
    if states.shape != (len(segments),) or set(np.unique(states)) != set(GROUPS):
        raise ValueError("Unexpected state codes")

    keep = np.ones(segments.shape[1], dtype=bool)
    curves = {signal: [] for signal in SIGNALS}
    for segment in segments:
        # MATLAB channels 2 and 3 hold the measured gray-matter BOLD and CSF traces.
        bold = bandpass(segment[:, 1], SAMPLE_INTERVAL)
        csf = bandpass(segment[:, 2], SAMPLE_INTERVAL)
        rows = lag_curve(bold, csf, keep, SAMPLE_INTERVAL)
        for signal in SIGNALS:
            curves[signal].append([row[signal + "_r"] for row in rows])
            if any(row[signal + "_n"] != len(segment) - abs(row["lag_frames"]) for row in rows):
                raise ValueError("Unexpected frame-pair counts for the released segments")

    lags = np.array([row["lag_s"] for row in rows])
    records = []
    for label, (state, _) in GROUPS.items():
        which = states == label
        for signal in SIGNALS:
            block = np.array(curves[signal])[which]
            if not np.isfinite(block).all():
                raise ValueError("Undefined segment correlation")
            lower, center, upper = np.percentile(block, [25, 50, 75], axis=0)
            for i, lag in enumerate(lags):
                records.append(dict(state=state, signal=signal, lag_s=round(float(lag), 2),
                                    segments=int(which.sum()), pairs_per_segment=rows[i][signal + "_n"],
                                    r_p25=lower[i], r_median=center[i], r_p75=upper[i]))
    return records


def draw(records, target):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True)
    fig.subplots_adjust(left=.08, right=.975, bottom=.22, top=.75, wspace=.15)
    fig.text(.08, .91, "BOLD–CSF coupling across sleep and wake segments", size=18, weight="bold")
    fig.text(.08, .835, "Median lag curves across 90-second segments. Bands span the 25th to 75th percentiles.",
             size=10, color="#445660")
    for ax, (signal, title) in zip(axes, SIGNALS.items()):
        ax.axhline(0, color="#aab3b7", lw=.8)
        ax.axvline(0, color="#939fa3", lw=.8)
        ax.axvline(3, color="#58676d", ls=":", lw=1)
        for state, color in GROUPS.values():
            rows = [r for r in records if r["state"] == state and r["signal"] == signal]
            x = [row["lag_s"] for row in rows]
            ax.fill_between(x, [row["r_p25"] for row in rows], [row["r_p75"] for row in rows],
                            color=color, alpha=.13, lw=0)
            ax.plot(x, [row["r_median"] for row in rows], color=color, lw=2.4,
                    label=f"{state} ({rows[0]['segments']})")
            fixed = next(row for row in rows if row["lag_s"] == 3)
            ax.scatter(3, fixed["r_median"], color=color, s=26, zorder=3,
                       edgecolor="white", linewidth=.6)
        ax.set(title=title, xlabel="Lag in seconds  (+ means CSF follows)", xlim=(-10, 10),
               ylim=(-1, 1), xticks=[-10, -5, 0, 3, 5, 10])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dbe1e0", lw=.5)
    axes[0].set_ylabel("Within-segment Pearson correlation")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(.07,.015), ncol=2, frameon=False)
    fig.text(.975, .055, "Source: Fultz et al. (2019), Figshare 9992054", ha="right", size=8, color="#445660")
    fig.savefig(target, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = measure(args.mat)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "state-curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    draw(records, args.output / "sleep-wake-coupling.png")


if __name__ == "__main__":
    main()
