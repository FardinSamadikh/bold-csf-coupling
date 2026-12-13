"""Render acquired anatomical sampling, time series and the lag curves."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from geometry import itk_pull

GM, CSF = "#126875", "#a44f16"
GREEN, GOLD = "#65d4ba", "#ffb04e"
INK, LIGHT = "#1d343f", "#587079"
CREDIT = "Acquired MRI · Huang et al. · OpenNeuro ds006623, v1.0.0 · sub-02, baseline rest run 1"


def ink(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aebdc2")
    ax.tick_params(colors=LIGHT)
    ax.grid(axis="y", color="#dce3e4", linewidth=.65)
    ax.set_axisbelow(True)


def heading(fig, title, sub, credit=None):
    fig.text(.07,.94,title,weight="bold",fontsize=19,color=INK)
    fig.text(.07,.884,sub,fontsize=10.5,color=LIGHT)
    fig.text(.07,.022,CREDIT if credit is None else credit,fontsize=8,color=LIGHT)


def layer(ax, mask, color, alpha):
    rgba = np.zeros((*mask.shape,4))
    rgba[mask] = to_rgba(color,alpha)
    ax.imshow(rgba,origin="lower",interpolation="nearest")


def orientation(ax, left, right):
    for xpos,tag in [(.03,left),(.93,right)]:
        ax.text(xpos,.91,tag,transform=ax.transAxes,color="white",fontsize=8,weight="bold",
                bbox=dict(facecolor="black",edgecolor="none",alpha=.65,pad=1.5))


def draw_anatomy(cache, ref, brain, cortex, csf, output):
    signal = np.asarray(ref.dataobj)
    low,high = np.percentile(signal[brain],[1,98])
    x,y,_ = np.rint(np.argwhere(csf).mean(0)).astype(int)
    zc = int(np.argmax(csf.sum((0,1))))
    fig,axs = plt.subplots(1,3,figsize=(12,5.2))
    fig.subplots_adjust(left=.055,right=.975,top=.79,bottom=.18,wspace=.15)
    heading(fig,"Where the two signals come from",
            "Functional reference and structural MRI · each selected EPI voxel contributes one time series")
    panels = [(axs[0],(slice(None),slice(None),15),cortex,GREEN,"Cortical mask · axial EPI"),
              (axs[1],(slice(x-11,x+12),slice(y-10,y+13),zc),csf,GOLD,"Fourth ventricle · axial EPI detail")]
    for ax,cut,roi,color,title in panels:
        ax.imshow(signal[cut].T,origin="lower",cmap="gray",vmin=low,vmax=high,interpolation="nearest")
        layer(ax,roi[cut].T,color,.70)
        if roi is csf:
            ax.contour(roi[cut].T,levels=[.5],colors=["#e18a29"],linewidths=.8)
        ax.set_title(title,fontsize=11,weight="bold",color=INK)
        ax.set_axis_off()
        orientation(ax,"L","R")
    # Sample a RAS sagittal plane at 1 mm through the mean location of the functional mask.
    center = nib.affines.apply_affine(ref.affine,np.argwhere(csf).mean(0))
    yy,zz = np.meshgrid(np.arange(-44,45)+center[1],np.arange(-43,44)+center[2],indexing="xy")
    world = np.stack((np.full_like(yy,center[0]),yy,zz),axis=-1)
    def sample(data,transform,order):
        coords = nib.affines.apply_affine(transform,world).transpose(2,0,1)
        return map_coordinates(data,coords,order=order,mode="constant")
    t1 = nib.load(cache / "anat.nii.gz")
    fs = nib.load(cache / "aseg.mgz")
    anatomy = sample(np.asarray(t1.dataobj),np.linalg.inv(t1.affine),1)
    labels = sample(np.asarray(fs.dataobj),np.linalg.inv(fs.affine) @ itk_pull(cache / "fsxfm.txt"),0)
    sampled = sample(csf.astype(np.uint8),np.linalg.inv(ref.affine),0).astype(bool)
    axs[2].imshow(anatomy,origin="lower",cmap="gray",vmin=0,vmax=np.percentile(anatomy,98))
    axs[2].contour(labels==15,levels=[.5],colors=[GOLD],linewidths=1.25)
    layer(axs[2],sampled,GOLD,.50)
    axs[2].set_title("Ventricular label · sagittal T1 detail",fontsize=11,weight="bold",color=INK)
    axs[2].set_axis_off()
    orientation(axs[2],"P","A")
    fig.legend(handles=[Patch(color=GREEN,label="Sampled cortex"),Patch(color=GOLD,label="Sampled fourth ventricle"),
                        Patch(facecolor="white",edgecolor=GOLD,linewidth=1.5,label="Full fourth-ventricle label on T1")],
               loc="lower center",bbox_to_anchor=(.50,.055),ncol=3,frameon=False,fontsize=9)
    fig.savefig(output/"sampling-masks.png",dpi=160,facecolor="white")
    plt.close(fig)


def draw_traces(gm,csf,filtered_gm,filtered_csf,fd,good,tr,limit,output,credit=None,discard=10):
    t = np.arange(len(gm))*tr
    fig,axs = plt.subplots(3,1,figsize=(11,7.5),gridspec_kw={"height_ratios":[1,1,.72]})
    fig.subplots_adjust(left=.085,right=.96,bottom=.11,top=.81,hspace=.80)
    heading(fig,"Measured cortical BOLD and ventricular signals",
            "First 120 s after initial-volume removal · the motion panel covers the entire run", credit)
    excerpt = t<120
    for ax,(a,b,title) in zip(axs[:2],[(gm,csf,"Unfiltered regional means"),
                                       (filtered_gm,filtered_csf,"After detrending and 0.01–0.10 Hz filtering")]):
        ax.plot(t[excerpt],a[excerpt],lw=1.3,color=GM,label="Cortical BOLD")
        ax.plot(t[excerpt],b[excerpt],lw=1.1,color=CSF,label="Fourth ventricle")
        ax.set(xlim=(0,120),ylabel="Mean voxel z")
        ax.set_title(title,loc="left",fontsize=11,weight="bold")
        ax.legend(loc="upper right",frameon=False,ncol=2,fontsize=8)
        ink(ax)
    if np.isfinite(fd).any():
        axs[2].plot(t,fd,color=GM,lw=.8)
        axs[2].axhline(limit,ls="--",color=LIGHT,lw=.9)
        axs[2].scatter(t[~good],fd[~good],s=19,color=CSF,zorder=4,label="Censored")
        axs[2].legend(loc="upper right",frameon=False,fontsize=8)
    else:
        axs[2].text(.5, .5, "No framewise displacement values available", transform=axs[2].transAxes,
                    ha="center", va="center", backgroundcolor="white", zorder=5)
    axs[2].set(xlim=(0,t[-1]),ylabel="FD (mm)",xlabel=f"Seconds after the first {discard} volumes")
    axs[2].set_title("Framewise displacement across the run",loc="left",fontsize=11,weight="bold")
    ink(axs[2])
    fig.savefig(output/"measured-traces.png",dpi=150,facecolor="white")
    plt.close(fig)


def draw_lags(rows,summary,output,credit=None):
    lags = np.array([r["lag_s"] for r in rows])
    fig,(ax,ax2) = plt.subplots(2,1,figsize=(9.5,6.3),sharex=True,gridspec_kw={"height_ratios":[3,1]})
    fig.subplots_adjust(left=.12,right=.95,bottom=.14,top=.80,hspace=.22)
    heading(fig,"Which signal leads in this run?",
            "Positive lag pairs a cortical sample with a later fourth-ventricle sample", credit)
    for name,color,label in [("bold",GM,"Cortical BOLD"),("negative_derivative",CSF,"Negative BOLD derivative")]:
        ax.plot(lags,[r[name+"_r"] for r in rows],color=color,marker=".",lw=1.7,label=label)
        selected = summary[name]
        if selected is None:
            continue
        ax.scatter([selected["lag_s"]],[selected["r"]],s=70,facecolors="white",edgecolors=color,lw=1.6,zorder=4)
    ax.axhline(0,color=LIGHT,lw=.8)
    ax.axvline(0,color=LIGHT,lw=.7,ls="--")
    ax.set_ylabel("Pearson correlation")
    ax.legend(loc="upper right",fontsize=9,frameon=False)
    ink(ax)
    ax2.bar(lags,[r["bold_n"] for r in rows],width=.60,color="#aec9cb")
    ax2.set_ylim(min(r["bold_n"] for r in rows)-3,max(r["bold_n"] for r in rows)+3)
    ax2.set(xlabel="Lag (seconds)",ylabel="Usable pairs",xlim=(lags.min()-.5,lags.max()+.5))
    ax2.set_xticks(np.arange(-8,9,2))
    ink(ax2)
    fig.savefig(output/"lag-and-pairs.png",dpi=155,facecolor="white")
    plt.close(fig)
