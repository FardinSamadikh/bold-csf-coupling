"""Build the illustrated guide from generated NIfTIs and the repository CLI."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.signal import detrend

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from coupling import bandpass, extract_nifti

TR = 0.607
TEAL, RUST, PLUM, INK = "#00695d", "#aa481c", "#67548c", "#203a42"


def make_inputs(folder):
    """Assign distinct time courses to two regions in a deliberately simple geometry."""
    rng = np.random.default_rng(280)
    shape, n = (34, 38, 25), 420
    x, y, z = np.indices(shape)
    r = ((x-16.5)/14)**2 + ((y-19)/16)**2 + ((z-13)/13.5)**2
    stem = ((x-16.5)/4.4)**2 + ((y-16)/5.2)**2 + (z/8)**2 < 1
    tissue = (r < 1) | stem
    gm = (r > .72) & (r < 1) & (z >= 7)
    csf = ((x-16.5)/2.7)**2 + ((y-16)/2.4)**2 < 1
    csf &= z < 4
    anatomy = np.where(tissue, 93 + 5*np.cos(y/5) + 3*np.sin(z/4), 0)
    anatomy[gm] += 14
    anatomy[csf] = 141
    t = np.arange(n)*TR
    base = np.sin(2*np.pi*.042*t) + .55*np.sin(2*np.pi*.078*t+.3)
    shifted = np.zeros_like(base)
    shifted[5:] = -base[:-5]
    data = np.broadcast_to(anatomy[..., None], (*shape, n)).astype("float32", copy=True)
    for mask, wave, scale in ((gm, base, 1.), (csf, shifted, -.7)):
        count = mask.sum()
        gain = rng.uniform(1.2, 3.8, (count,1))
        drift = scale*(.01*(t-t.mean()) + .48*np.sin(2*np.pi*.003*t))
        fast = .40*np.sin(2*np.pi*.20*t+scale)
        data[mask] += gain * (wave + drift + fast) + rng.normal(0, .28, (count,n))
    first = tuple(np.argwhere(gm)[0])
    data[first] = data[first][0]  # Deliberate constant voxel to test the extraction gate.
    keep = np.ones(n, dtype=bool)
    keep[:14] = keep[100:103] = keep[200:220] = keep[380:383] = False
    affine = np.diag([2.5, 2.5, 2.5, 1.])
    for name, array in (("fmri", data), ("gm", gm.astype("uint8")), ("csf", csf.astype("uint8"))):
        image = nib.Nifti1Image(array, affine)
        image.header.set_xyzt_units("mm", "sec")
        if name == "fmri":
            image.header.set_zooms((2.5, 2.5, 2.5, TR))
        nib.save(image, folder / (name+".nii"))
    np.savetxt(folder/"keep.txt", keep.astype(int), fmt="%d")
    return anatomy, gm, csf, data[gm][[1, len(data[gm])//2, -1]], keep


def canvas(rows, height, title):
    fig, axes = plt.subplots(rows, 1, figsize=(8.2, height), sharex=True, squeeze=False,
                             layout="constrained")
    fig.suptitle(title, fontsize=16, weight="bold", color=INK)
    for axis in axes.flat:
        axis.grid(axis="y", alpha=.20)
    return fig, axes[:, 0]


def save(fig, name):
    fig.savefig(HERE / (name + ".png"), dpi=150, facecolor="white")
    plt.close(fig)


def plot_masks(anatomy, gm, csf):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.25), layout="constrained")
    fig.suptitle("Sampling two regions in a geometric fMRI phantom", fontsize=16, weight="bold")
    views = [(np.s_[17,:,:], "Sagittal · x = 17"),
             (np.s_[:,:,14], "Axial · z = 14"),
             (np.s_[:,:,0], "Lowest axial slice · z = 0")]
    for ax, (cut,title) in zip(axes, views):
        ax.imshow(anatomy[cut].T, origin="lower", cmap="gray", vmin=0, vmax=150, interpolation="nearest")
        for mask,color in ((gm,"#40dac1"),(csf,"#ff975e")):
            m = mask[cut].T
            if m.any():
                rgba = np.zeros((*m.shape,4))
                rgba[m] = matplotlib.colors.to_rgba(color,.68)
                ax.imshow(rgba, origin="lower", interpolation="nearest")
        ax.set_title(title, size=10); ax.set_axis_off()
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#40dac1",label="Cortical GM proxy"),
                        Patch(color="#ff975e",label="Inferior CSF proxy")],
               loc="outside lower center", ncol=2, frameon=False)
    save(fig,"01-masks")


def plot_voxels(samples, gm_trace):
    n = len(gm_trace)
    t = np.arange(n)*TR
    fig, axes = canvas(2, 4.9, "Standardize each voxel, then average within the mask")
    for i,(sample,color) in enumerate(zip(samples, ("#577997", "#9f754a", "#9385ad"))):
        axes[0].plot(t, sample, color=color, lw=1.1, label=f"Voxel {i+1}")
        axes[1].plot(t, (sample-sample.mean())/sample.std(), color=color, lw=.8, alpha=.65)
    axes[0].set_ylabel("fMRI intensity (a.u.)")
    axes[0].legend(ncol=3, frameon=False, fontsize=8, loc="upper right")
    axes[1].plot(t, gm_trace, color=TEAL, lw=2.2, label="Mean of all usable GM z-scores")
    axes[1].set_ylabel("Standardized signal")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].set(xlim=(32,78), xlabel="Time in run (s)")
    save(fig,"02-voxel-means")


def plot_filter(raw_b, raw_c, b, c):
    fig, axes = canvas(3, 6.0, "From regional time courses to the negative BOLD derivative")
    for ax, label, raw, filtered, color in zip(axes, ("GM BOLD","CSF"), (raw_b,raw_c), (b,c), (TEAL,RUST)):
        t = np.arange(len(raw))*TR
        ax.plot(t, raw, color="#9aa6aa", lw=1, label="Extracted")
        ax.plot(t, detrend(raw), color=PLUM, alpha=.84, lw=1, ls="--", label="Detrended")
        ax.plot(t, filtered, color=color, lw=1.9, label="Bandpassed")
        ax.set_ylabel(label+" (z units)")
    axes[0].legend(ncol=3,loc="upper right",frameon=False,fontsize=8)
    axes[2].plot(t, -np.gradient(b,TR), color=PLUM, lw=1.8)
    axes[2].axhline(0,color="#87999b",lw=.7)
    axes[2].set(xlim=(30,92), xlabel="Time in run (s)", ylabel="−dB/dt (z units/s)")
    save(fig,"03-filter-derivative")


def plot_pairs(keep):
    fig, ax = plt.subplots(figsize=(8.2, 3.35), layout="constrained")
    ax.set_title("Pairing across five frames on the acquisition clock", weight="bold", size=15)
    for frame in range(95,107):
        if not keep[frame]: ax.axvspan(frame-.5,frame+.5,color="#e5e8e8",zorder=0)
    starts = [96,98,100]
    labels = []
    for row, i in enumerate(starts):
        j = i + 5
        usable = keep[i] and keep[j]
        color = TEAL if usable else RUST
        ax.plot([i,j],[row,row],color=color,lw=2)
        for frame,mark in ((i,"o"),(j,"s")):
            ax.scatter(frame,row,marker=mark,s=95,facecolor=color if keep[frame] else "white",
                       edgecolor=color,zorder=3,lw=1.7)
            if not keep[frame]:
                ax.scatter(frame,row,marker="x",color=color,zorder=4,s=34)
        labels.append(f"{i} → {j}   " + ("keep" if usable else "drop"))
    ax.set(xlim=(94.7,106.3), ylim=(2.65,-.65), yticks=range(3), yticklabels=labels,
           xticks=range(95,107), xlabel="Original frame index")
    ax.text(101, -.42, "censored", ha="center", va="center", fontsize=9)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y",length=0)
    save(fig,"04-censor-pairs")


def plot_curve(rows, summary):
    fig, (ax,counts) = canvas(2, 5.1, "A coupling estimate and the frame pairs behind it")
    lags = [float(r["lag_s"]) for r in rows]
    for col, name, key, color in (("bold_r","BOLD and CSF","bold",TEAL),
                                  ("negative_derivative_r","−dB/dt and CSF","negative_derivative",PLUM)):
        entry = summary[key]
        ax.plot(lags,[float(r[col]) for r in rows],color=color,lw=2,label=name)
        ax.scatter(entry["lag_s"],entry["r"],color=color,edgecolor="white",s=68,zorder=3)
    ax.axhline(0,color="#87999b",lw=.7)
    ax.set_ylabel("Pearson r"); ax.set_ylim(-1.15,1.15)
    ax.legend(frameon=False,fontsize=8,ncol=2,loc="lower left")
    counts.plot(lags,[int(r["bold_n"]) for r in rows],color=INK,marker=".",lw=1.7)
    counts.set(xlabel="Lag of CSF relative to BOLD or −dB/dt (s)",ylabel="Usable pairs")
    save(fig,"05-lag-qc")


def run(folder):
    anatomy, gm, csf, samples, keep = make_inputs(folder)
    files = [folder/(name+".nii") for name in ("fmri","gm","csf")]
    gm_trace, csf_trace, usable = extract_nifti(*files, TR)
    subprocess.run([sys.executable, str(HERE.parent/"coupling.py"), "--fmri", str(files[0]),
                    "--gm-mask",str(files[1]), "--csf-mask",str(files[2]),
                    "--good-frames",str(folder/"keep.txt"), "--tr-seconds",str(TR),
                    "--window-seconds","240","--out",str(folder/"results")], check=True)
    for name in ("curve.csv","summary.json"):
        (HERE/name).write_bytes((folder/"results"/name).read_bytes())
    summary = json.loads((HERE/"summary.json").read_text())
    with (HERE/"curve.csv").open() as f: rows=list(csv.DictReader(f))
    assert summary["gm_csf_voxels"] == usable == [int(gm.sum())-1, int(csf.sum())]
    assert abs(summary["bold"]["lag_s"] - 5*TR) < 1e-9
    n = summary["frames"]
    assert summary["bold"]["pairs"] == int((keep[:n-5] & keep[5:n]).sum())
    b,c = gm_trace[:n], csf_trace[:n]
    plot_masks(anatomy,gm,csf); plot_voxels(samples,gm_trace)
    plot_filter(b,c,bandpass(b,TR),bandpass(c,TR)); plot_pairs(keep); plot_curve(rows,summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-inputs", type=Path, help="Write synthetic NIfTIs in a new directory")
    args = parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":INK,
                         "text.color":INK,"xtick.color":INK,"ytick.color":INK,"axes.axisbelow":True})
    if args.save_inputs:
        args.save_inputs.mkdir(parents=True, exist_ok=False)
        run(args.save_inputs)
    else:
        with TemporaryDirectory() as temp: run(Path(temp))
