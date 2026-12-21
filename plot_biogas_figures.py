"""Draw manuscript Figures 1–4 and 9 from the study's archived tables.

Run python plot_biogas_figures.py --results results --out figures
The input folder contains data, tables, audit and revision2. The --ale option
can point to reference_revision2 when using the reference_results folder.
No model is fitted. CHONG LIU.
"""
from pathlib import Path
import json, argparse, warnings, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, FixedLocator
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results', default='results', type=Path)
parser.add_argument('--ale', type=Path)
parser.add_argument('--out',default='figures',type=Path)
parser.add_argument('--draft',action='store_true')
parser.add_argument('--panels',action='store_true',help='Also save individual panels.')
args=parser.parse_args()
ROOT=args.results
AUDIT_DIR=ROOT/'audit'
TABLE_DIR=ROOT/'tables'
FIG=args.out
ALE_DIR=args.ale or ROOT/'revision2'
FIG.mkdir(exist_ok=True,parents=True)
TARGET = "biogas_rate_STP_mL_d"
DATE_COL = "date"
RANDOM_STATE = 42
BOOTSTRAP_REPS = 1000

SPLIT_WINDOWS = {
    "train": ("2024-04-22", "2024-08-07"),
    "validation": ("2024-08-08", "2024-09-04"),
    "calibration": ("2024-09-05", "2024-09-20"),
    "test": ("2024-09-21", "2024-10-18"),
}

COLORS = {
    # Exact visual tokens from the original manuscript figure script.
    "navy": "#3C5488",
    "blue": "#4DBBD5",
    "green": "#00A087",
    "red": "#E64B35",
    "coral": "#F39B7F",
    "teal": "#91D1C2",
    "lavender": "#8491B4",
    "brown": "#7E6148",
    "sand": "#B09C85",
    "ink": "#2B2B2B",
    "grey": "#8A8F96",
}

REACTORS = ["RI-FLEX", "R2-FLEX", "R3-FIXED DOME", "R4-FIXED DOME"]
REACTOR_LABELS = {"RI-FLEX": "R1-FLEX"}
REACTOR_COLORS = {
    "RI-FLEX": COLORS["green"],
    "R2-FLEX": COLORS["blue"],
    "R3-FIXED DOME": COLORS["coral"],
    "R4-FIXED DOME": COLORS["lavender"],
}
MODEL_COLORS = {
    "ExtraTrees": COLORS["navy"],
    "XGBoost": COLORS["blue"],
    "CatBoost": COLORS["green"],
    "RandomForest": COLORS["coral"],
    "LightGBM": COLORS["lavender"],
    "Ridge": COLORS["sand"],
    "KNN": COLORS["red"],
    "MLP": COLORS["teal"],
    "SVR": COLORS["brown"],
}
AXIS_LABEL_SIZE = 18.0
TICK_LABEL_SIZE = 14.2
LEGEND_SIZE = 13.2


def reactor_label(name: str) -> str:
    return REACTOR_LABELS.get(name, name)


def reactor_tick_labels(order: list[str]) -> list[str]:
    return [reactor_label(value).replace(" ", "\n") for value in order]


def configure_style() -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 600,
            "axes.linewidth": 1.7,
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "xtick.major.size": 7.2,
            "ytick.major.size": 7.2,
            "xtick.major.width": 1.55,
            "ytick.major.width": 1.55,
            "xtick.minor.size": 4.2,
            "ytick.minor.size": 4.2,
            "xtick.minor.width": 1.15,
            "ytick.minor.width": 1.15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax, xlabel: str = "", ylabel: str = "") -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color(COLORS["ink"])
        ax.spines[spine].set_linewidth(1.7)
    ax.xaxis.set_ticks_position("bottom")
    ax.yaxis.set_ticks_position("left")
    ax.tick_params(axis="x", which="major", bottom=True, top=False, colors=COLORS["ink"], width=1.55, length=7.2, direction="out", labelsize=TICK_LABEL_SIZE)
    ax.tick_params(axis="y", which="major", left=True, right=False, colors=COLORS["ink"], width=1.55, length=7.2, direction="out", labelsize=TICK_LABEL_SIZE)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_fontsize(TICK_LABEL_SIZE)
    ax.set_xlabel(xlabel, fontweight="bold", labelpad=7)
    ax.set_ylabel(ylabel, fontweight="bold", labelpad=7)


def numeric_ticks(ax, x: bool = True, y: bool = True, n: int = 5) -> None:
    if x:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=n, prune=None))
    if y:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=n, prune=None))


def label_panels(axes, x: float = -0.065, y: float = 1.045) -> None:
    for label, ax in zip("abcdefghijklmnopqrstuvwxyz", np.asarray(axes).reshape(-1)):
        ax.text(x, y, f"({label})", transform=ax.transAxes, fontsize=20, fontweight="normal", va="top")


def configure_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 600,
            "axes.labelsize": 15.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 11.5,
            "axes.linewidth": 1.7,
            "xtick.major.size": 7.2,
            "ytick.major.size": 7.2,
            "xtick.major.width": 1.55,
            "ytick.major.width": 1.55,
            "xtick.minor.size": 4.2,
            "ytick.minor.size": 4.2,
            "xtick.minor.width": 1.15,
            "ytick.minor.width": 1.15,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def correlation_pvalues(data: pd.DataFrame, method: str) -> pd.DataFrame:
    pvalues = pd.DataFrame(np.nan, index=data.columns, columns=data.columns, dtype=float)
    for i, first in enumerate(data.columns):
        for j, second in enumerate(data.columns):
            pair = data[[first, second]].dropna()
            if i == j:
                pvalues.loc[first, second] = 0.0
            elif len(pair) >= 4 and pair[first].nunique() > 1 and pair[second].nunique() > 1:
                if method == "spearman":
                    _, pvalue = stats.spearmanr(pair[first], pair[second])
                else:
                    _, pvalue = stats.pearsonr(pair[first], pair[second])
                pvalues.loc[first, second] = pvalue
    return pvalues


def star_label(pvalue: float) -> str:
    if not np.isfinite(pvalue):
        return ""
    if pvalue < 0.001:
        return "***"
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return ""


def draw_diagonal_group_bracket(ax, start: int, end: int, label: str, offset: float, fontsize: float = 11.8) -> None:
    x0 = start - 0.5
    x1 = end + 0.5
    y0 = start - 1.08 - offset
    y1 = end - 0.08 - offset
    ax.plot([x0, x1], [y0, y1], color=COLORS["ink"], lw=1.35, clip_on=False)
    ax.plot([x0, x0 + 0.28], [y0, y0 - 0.20], color=COLORS["ink"], lw=1.35, clip_on=False)
    ax.plot([x1 - 0.22, x1], [y1 + 0.16, y1], color=COLORS["ink"], lw=1.35, clip_on=False)
    ax.text((x0 + x1) / 2 + 0.35, (y0 + y1) / 2 - 0.18, label, rotation=-48,
            ha="center", va="center", fontsize=fontsize, fontweight="bold", fontstyle="italic",
            color=COLORS["ink"], clip_on=False)


def draw_lower_triangle_corr_heatmap(
    ax,
    correlation: pd.DataFrame,
    pvalues: pd.DataFrame,
    group_labels: list[str],
    cmap,
    colorbar_label: str,
) -> None:
    labels = list(correlation.columns)
    count = len(labels)
    norm = plt.Normalize(-1, 1)
    for i, row_label in enumerate(labels):
        for j, column_label in enumerate(labels):
            if j > i:
                continue
            value = correlation.loc[row_label, column_label]
            if not np.isfinite(value):
                facecolor = "white"
                value_text = "NA"
                text_color = COLORS["ink"]
            else:
                facecolor = cmap(norm(value))
                value_text = f"{value:.2f}"
                text_color = "white" if abs(value) > 0.68 else COLORS["ink"]
            ax.add_patch(patches.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=facecolor, edgecolor="white", linewidth=0.95))
            ax.text(j, i - 0.07, value_text, ha="center", va="center", fontsize=10.0, fontweight="bold", color=text_color)
            significance = star_label(pvalues.loc[row_label, column_label])
            if significance and i != j:
                ax.text(j, i + 0.25, significance, ha="center", va="center", fontsize=8.8, fontweight="bold", color=text_color)
    ax.set_xlim(-0.5, count + 2.55)
    ax.set_ylim(count - 0.5, -1.05)
    ax.set_aspect("equal")
    ax.set_xticks(range(count)); ax.set_yticks(range(count))
    ax.set_xticklabels(labels, rotation=90, ha="center", va="top", fontsize=11.4, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=11.4, fontweight="bold")
    ax.tick_params(axis="both", which="major", length=7.0, width=1.55, colors=COLORS["ink"], direction="out")
    for spine in ax.spines.values():
        spine.set_visible(False)
    names = pd.Series(group_labels, index=labels)
    bracket_labels = {"Target": "Output", "History": "History", "Operation": "Operation", "Weather": "Weather"}
    start = 0; bracket_index = 0
    while start < count:
        group_name = names.iloc[start]
        end = start
        while end + 1 < count and names.iloc[end + 1] == group_name:
            end += 1
        if group_name != "Target":
            draw_diagonal_group_bracket(ax, start, end, bracket_labels[group_name], 0.18 + bracket_index * 0.10)
        start = end + 1; bracket_index += 1
    scalar = plt.cm.ScalarMappable(cmap=cmap, norm=norm); scalar.set_array([])
    cax = ax.inset_axes([0.62, 0.53, 0.31, 0.04], transform=ax.transAxes)
    colorbar = plt.colorbar(scalar, cax=cax, orientation="horizontal")
    colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    colorbar.ax.tick_params(labelsize=11.2, width=1.15, length=4.5)
    for tick in colorbar.ax.get_xticklabels():
        tick.set_fontweight("bold")
    colorbar.set_label(colorbar_label, fontsize=11.5, fontweight="bold", labelpad=4)


def align_outer_footprints(fig,axes):
    """Fit each panel's full decoration footprint to an aligned grid cell."""
    arr=np.asarray(axes)
    if arr.ndim==1:arr=arr.reshape((-1,1) if len(arr)==4 else (1,-1))
    fig.canvas.draw();ren=fig.canvas.get_renderer()
    bounds=[ax.get_tightbbox(ren).transformed(fig.transFigure.inverted()) for ax in arr.flat]
    targets=[]
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            col=[bounds[rr*arr.shape[1]+c] for rr in range(arr.shape[0])]
            row=bounds[r*arr.shape[1]:(r+1)*arr.shape[1]]
            targets.append((min(b.x0 for b in col), min(b.y0 for b in row),max(b.x1 for b in col), max(b.y1 for b in row)))
    for _ in range(3):
        fig.canvas.draw();ren=fig.canvas.get_renderer()
        for ax,t in zip(arr.flat,targets):
            if ax.get_aspect()!='auto':continue
            b=ax.get_tightbbox(ren).transformed(fig.transFigure.inverted());p=ax.get_position()
            x0=p.x0+t[0]-b.x0;y0=p.y0+t[1]-b.y0
            x1=p.x1+t[2]-b.x1;y1=p.y1+t[3]-b.y1
            if x1>x0 and y1>y0:ax.set_position([x0,y0,x1-x0,y1-y0])
    fig.canvas.draw()
    return [[round(v,5) for v in ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).bounds] for ax in arr.flat]


def export_file(fig,path,dpi=600):
    fig.savefig(path.with_suffix('.png'),dpi=110 if args.draft else dpi,
                bbox_inches='tight',pad_inches=.12,facecolor='white',metadata={'Author':'CHONG LIU'})
    if not args.draft:
        fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.12,facecolor='white',
                    metadata={'Author':'CHONG LIU','Creator':'CHONG LIU'})

def export_subfigures(fig,axes,stem):
    """Independent vector-artist renders on newly sized canvases, never image crops."""
    folder=FIG/stem/'subfigures';folder.mkdir(parents=True,exist_ok=True)
    serialized=pickle.dumps(fig)
    main=list(np.asarray(axes).flat)
    indices=[fig.axes.index(ax) for ax in main]
    for n,index in enumerate(indices):
        single=pickle.loads(serialized);ax=single.axes[index]
        for other in list(single.axes):
            if other is not ax:single.delaxes(other)
        for leg in list(single.legends):leg.remove()
        # Reintroduce the shared reactor key only for panels with reactor-series artists.
        h,l=ax.get_legend_handles_labels()
        if ax.get_legend() is None and h and stem.startswith(('Fig04','Fig05')):
            ax.legend(h,l,frameon=False,loc='lower left',bbox_to_anchor=(0,1.08),ncol=2,fontsize=11)
        wide=stem.startswith('Fig06')
        single.set_size_inches((10.2,3.7) if wide else (8.4,6.5))
        if stem.startswith('Fig02') and n<2:single.set_size_inches(10.5,8.5)
        ax.set_position([.20,.18,.73,.68] if not wide else [.13,.22,.83,.53])
        if not ax.get_xlabel() and wide:ax.set_xlabel('Evaluation date',fontweight='bold')
        export_file(single,folder/f'{stem}_{chr(97+n)}')
        plt.close(single)


def save_composite_figure(fig,stem,axes):
    n=int(stem[3:5])
    arr=list(np.asarray(axes).flat)
    for ax in arr:
        for t in ax.get_xticklabels():
            t.set_rotation(0)
            t.set_ha('center')
        for t in ax.texts:
            if t.get_text() in ['(a)','(b)','(c)','(d)']:
                t.set_position((-.085,1.055))
                t.set_horizontalalignment('left')
                t.set_verticalalignment('bottom')
    if n==2:
        heat={'Biogas_STP':'q','Biogas_lag1':'L1','Biogas_lag2':'L2',
              'Biogas_roll3':'M3','Biogas_roll7':'M7','Biogas_delta1':'Δq',
              'Manure':'F','Water':'W','T_local':'Tl','T_mean':'Tm',
              'Solar':'S','Precip':'P','VPD':'VPD','T_range':'ΔT'}
        for ax in arr[:2]:
            ax.set_xticks(ax.get_xticks(),[heat.get(t.get_text(),t.get_text()) for t in ax.get_xticklabels()],rotation=0,fontsize=10.2,fontweight='bold')
            ax.set_yticks(ax.get_yticks(),[heat.get(t.get_text(),t.get_text()) for t in ax.get_yticklabels()],fontsize=11,fontweight='bold')
        ax=arr[2]
        ax.set_yticks(ax.get_yticks(),[heat.get(t.get_text(),t.get_text()) for t in ax.get_yticklabels()],fontweight='bold')
        ax.set_xlim(left=-.022)
        arr[3].set_xlim(-.2,2.2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fig.tight_layout(pad=1.5,w_pad=2.4,h_pad=2.4,rect=(0,0,1,.97) if fig.legends else None)
    align_outer_footprints(fig,axes)
    export_file(fig,FIG/f'image{n}')
    print('Fig.',n,flush=True)
    if args.panels:export_subfigures(fig,axes,stem)
    plt.close(fig)

def draw_records(eligible,predictions):
    configure_style()
    configure_publication_style()
    reactor_order = [name for name in REACTORS if name in set(eligible["reactor_id"].dropna())]
    reactor_palette = {name: REACTOR_COLORS[name] for name in reactor_order}
    split_colors = {"train": "#EDF4FC", "validation": "#F2F7EC", "calibration": "#FFF5DD", "test": "#FBEAEA"}

    # Reconstructed gas rates.
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.6))
    fig.subplots_adjust(hspace=0.42, wspace=0.24)
    ax = axes[0, 0]
    ledger = pd.read_csv(AUDIT_DIR / "eligibility_ledger.csv")
    ledger[DATE_COL] = pd.to_datetime(ledger[DATE_COL])
    source_positive = ledger.loc[pd.to_numeric(ledger[TARGET], errors="coerce") > 0, TARGET].astype(float)
    primary_positive = eligible.loc[eligible[TARGET] > 0, TARGET].astype(float)
    combined_positive = pd.concat([source_positive, primary_positive], ignore_index=True)
    log_bins = np.logspace(np.log10(combined_positive.min()), np.log10(combined_positive.max()), 33)
    # Keep both data extrema in the histogram, even when logspace rounds inward.
    log_bins[0],log_bins[-1]=combined_positive.min(),combined_positive.max()
    assert np.array_equal(np.sort(source_positive),np.sort(primary_positive))
    assert np.histogram(primary_positive,bins=log_bins)[0].sum()==len(primary_positive)
    ax.text(.03,.68,f"n = {len(primary_positive)}",ha="left",transform=ax.transAxes,fontsize=13)
    ax.hist(source_positive, bins=log_bins, histtype="step", color=COLORS["coral"], lw=2.0, label="Positive rates")
    ax.hist(primary_positive, bins=log_bins, color=COLORS["green"], alpha=0.74, edgecolor="white", linewidth=0.8, label="Modelling records")
    ax.set_xscale("log")
    ax.legend(frameon=False, loc="upper left")
    style_axis(ax, r"Corrected gas rate (mL d$^{-1}$)", "Frequency")

    ax = axes[0, 1]
    sns.violinplot(data=eligible, x="reactor_id", y=TARGET, order=reactor_order, palette=reactor_palette, hue="reactor_id", legend=False, inner=None, linewidth=0.8, cut=0, ax=ax)
    sns.boxplot(data=eligible, x="reactor_id", y=TARGET, order=reactor_order, width=0.18, showcaps=True,
                boxprops={"facecolor": "white", "edgecolor": COLORS["ink"], "linewidth": 1.2},
                medianprops={"color": COLORS["red"], "linewidth": 1.7},
                whiskerprops={"color": COLORS["ink"], "linewidth": 1.1},
                capprops={"color": COLORS["ink"], "linewidth": 1.1}, showfliers=False, ax=ax)
    ax.set_yscale("symlog", linthresh=100)
    ax.set_xticks(np.arange(len(reactor_order)))
    ax.set_xticklabels(reactor_tick_labels(reactor_order))
    style_axis(ax, "", r"Corrected gas rate (mL d$^{-1}$)")

    ax = axes[1, 0]
    source_context = ledger.loc[pd.to_numeric(ledger[TARGET], errors="coerce") > 0].copy()
    for reactor in reactor_order:
        raw_subset = source_context.loc[source_context["reactor_id"] == reactor].sort_values(DATE_COL)
        subset = eligible.loc[eligible["reactor_id"] == reactor].sort_values(DATE_COL)
        ax.scatter(raw_subset[DATE_COL], raw_subset[TARGET], s=27, facecolors="white", edgecolors=reactor_palette[reactor], alpha=0.54, linewidths=1.15, zorder=2)
        ax.plot(subset[DATE_COL], subset[TARGET], lw=1.8, color=reactor_palette[reactor], alpha=0.92, label=reactor_label(reactor))
    ax.set_yscale("symlog", linthresh=100)
    for split, (start, end) in SPLIT_WINDOWS.items():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=split_colors[split], alpha=0.34, zorder=-5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    style_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=COLORS["ink"], markeredgewidth=1.2, markersize=7, label="Positive rates"),
        Line2D([0], [0], color=COLORS["ink"], lw=2.0, label="Modelling records"),
    ]
    reactor_handles = [Line2D([0], [0], color=reactor_palette[name], lw=2.0, label=reactor_label(name)) for name in reactor_order]
    ax.legend(handles=style_handles + reactor_handles, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.06, 1.21), borderaxespad=0, handlelength=1.8, columnspacing=0.95, handletextpad=0.45)
    style_axis(ax, "Date", r"Corrected gas rate (mL d$^{-1}$)")

    ax = axes[1, 1]
    for reactor in reactor_order:
        subset = eligible.loc[eligible["reactor_id"] == reactor]
        ax.scatter(subset["gas_temperature_C"], subset[TARGET], s=48, facecolors="none", edgecolors=reactor_palette[reactor], alpha=0.75, linewidths=1.35, label=reactor_label(reactor))
    relation = eligible[["gas_temperature_C", TARGET]].dropna()
    relation = relation.loc[relation[TARGET] >= 0]
    if len(relation) > 2:
        coefficient = np.polyfit(relation["gas_temperature_C"], np.log1p(relation[TARGET]), 1)
        line_x = np.linspace(relation["gas_temperature_C"].min(), relation["gas_temperature_C"].max(), 100)
        ax.plot(line_x, np.expm1(np.polyval(coefficient, line_x)), color=COLORS["ink"], lw=2.0)
    ax.set_yscale("symlog", linthresh=100)
    style_axis(ax, "Local air temperature (°C)", r"Corrected gas rate (mL d$^{-1}$)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.24), handletextpad=0.6, columnspacing=1.2)
    label_panels(axes)
    save_composite_figure(fig, "Fig01_locked_split", axes)

    # Training-window associations.
    groups = {
        "History": ["biogas_lag1", "biogas_lag2", "biogas_roll3", "biogas_roll7", "biogas_delta1"],
        "Operation": ["manure_fed_kg", "water_kg"],
        "Weather": ["air_temp_in_situ_lag1", "daily_mean_air_temp_lag1", "daily_solar_lag1", "daily_precip_lag1", "daily_vpd_lag1", "daily_temp_range_lag1"],
    }
    groups = {group: [name for name in names if name in eligible.columns] for group, names in groups.items()}
    assoc_features = [name for group in groups.values() for name in group]
    assoc = eligible.loc[eligible["split"] == "train", [TARGET] + assoc_features].copy()
    assoc[assoc_features] = assoc[assoc_features].apply(pd.to_numeric, errors="coerce")
    assoc_features = [name for name in assoc_features if assoc[name].notna().any()]
    assoc = assoc[[TARGET] + assoc_features]
    short = {
        TARGET: "Biogas_STP", "biogas_lag1": "Biogas_lag1", "biogas_lag2": "Biogas_lag2",
        "biogas_roll3": "Biogas_roll3", "biogas_roll7": "Biogas_roll7", "biogas_delta1": "Biogas_delta1",
        "manure_fed_kg": "Manure", "water_kg": "Water", "air_temp_in_situ_lag1": "T_local",
        "daily_mean_air_temp_lag1": "T_mean", "daily_solar_lag1": "Solar", "daily_precip_lag1": "Precip",
        "daily_vpd_lag1": "VPD", "daily_temp_range_lag1": "T_range",
    }
    display = assoc.rename(columns=short)
    group_labels = ["Target"] + [group for group, names in groups.items() for name in names if name in assoc_features]
    pearson = display.corr(method="pearson")
    spearman = display.corr(method="spearman")
    pearson_p = correlation_pvalues(display, "pearson")
    spearman_p = correlation_pvalues(display, "spearman")
    fig = plt.figure(figsize=(19.2, 13.4))
    grid = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.35, 0.82], hspace=0.42, wspace=0.16)
    axes = np.array([[fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])], [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]])
    cmap = sns.color_palette("Spectral_r", as_cmap=True)
    draw_lower_triangle_corr_heatmap(axes[0, 0], pearson, pearson_p, group_labels, cmap, "Pearson r")
    draw_lower_triangle_corr_heatmap(axes[0, 1], spearman, spearman_p, group_labels, cmap, "Spearman ρ")

    imputed = assoc[assoc_features].fillna(assoc[assoc_features].median())
    mi = mutual_info_regression(imputed, assoc[TARGET], random_state=RANDOM_STATE)
    feature_group = {name: group for group, names in groups.items() for name in names}
    spearman_target = assoc[[TARGET] + assoc_features].corr(method="spearman")[TARGET].drop(TARGET)
    mi_frame = pd.DataFrame({
        "feature": assoc_features,
        "display": [short[name] for name in assoc_features],
        "mutual_information": mi,
        "spearman": [spearman_target.get(name, np.nan) for name in assoc_features],
        "group": [feature_group[name] for name in assoc_features],
    }).sort_values("mutual_information")
    # Rank only varying predictors. In the correlation matrices, the constant
    # feed remains visible with undefined correlations. Keep the original
    # estimator's column order and random stream for all other predictors.
    varying=imputed.nunique()>1
    mi_frame=mi_frame[mi_frame.feature.isin(varying[varying].index)]
    assert 'manure_fed_kg' not in set(mi_frame.feature)
    ax = axes[1, 0]
    group_colors = {"History": COLORS["blue"], "Operation": COLORS["green"], "Weather": COLORS["coral"]}
    ax.barh(mi_frame["display"], mi_frame["mutual_information"], color=[group_colors[value] for value in mi_frame["group"]], edgecolor="white", linewidth=1.0)
    for y_index, row in enumerate(mi_frame.itertuples()):
        association_size = 0.0 if pd.isna(row.spearman) else min(abs(row.spearman), 1.0)
        ax.scatter(row.mutual_information, y_index, s=95 + 520 * association_size, facecolors="white", edgecolors=COLORS["ink"], linewidths=1.2, zorder=3)
    style_axis(ax, "Mutual information (nats)", ""); numeric_ticks(ax, x=True, y=False, n=5)

    ax = axes[1, 1]
    summary = mi_frame.groupby("group").agg(mean_abs_spearman=("spearman", lambda values: np.nanmean(np.abs(values))), mean_mi=("mutual_information", "mean"), features=("feature", "count")).reindex(["History", "Operation", "Weather"]).dropna()
    print(summary.to_string())
    xpos = np.arange(len(summary))
    edgecolors = [group_colors[name] for name in summary.index]
    ax.scatter(xpos, summary["mean_abs_spearman"], s=850 * (summary["mean_mi"] / (summary["mean_mi"].max() + 1e-12) + 0.25), facecolors="white", edgecolors=edgecolors, linewidths=3.0)
    ax.plot(xpos, summary["mean_abs_spearman"], color=COLORS["grey"], lw=1.4, alpha=0.7)
    for x_index, row in enumerate(summary.itertuples()):
        ax.text(x_index, row.mean_abs_spearman + 0.069, f"n = {int(row.features)}", ha="center", fontsize=16.0, fontweight="bold", color=COLORS["ink"])
    ax.set_xticks(xpos); ax.set_xticklabels(summary.index, fontweight="bold")
    ax.set_ylim(0, min(1.0, summary["mean_abs_spearman"].max() + 0.16))
    style_axis(ax, "", "Mean |Spearman ρ|"); numeric_ticks(ax, x=False, y=True, n=5)
    label_panels(axes)
    save_composite_figure(fig, "Fig02_association_analysis", axes)

    # Common-evaluation comparison; parameters are not selected on this ranking.
    performance = pd.read_csv(TABLE_DIR / "Table_1_all_models_evaluation.csv")
    performance = performance.loc[performance["type"] == "ML"].sort_values("RMSE_mL_d")
    order = performance["model"].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.0))
    metrics = [("RMSE_mL_d", r"Evaluation RMSE (mL d$^{-1}$)"),
               ("MAE_mL_d", r"Evaluation MAE (mL d$^{-1}$)"),
               ("R2", r"Evaluation $R^2$"), ("TOPSIS", "TOPSIS closeness")]
    for ax, (column, xlabel) in zip(axes.reshape(-1), metrics):
        bars = ax.barh(order, performance[column], color=[MODEL_COLORS.get(n, COLORS["grey"]) for n in order], edgecolor="white", linewidth=.8, alpha=.92)
        for name, bar in zip(order, bars):
            if name == "RandomForest":bar.set_edgecolor(COLORS["ink"]);bar.set_linewidth(2)
        ax.set_yticks(np.arange(len(order)),[{"RandomForest":"RF","Ridge":"Ridge regression"}.get(k,k) for k in order])
        ax.invert_yaxis();style_axis(ax,xlabel,"");numeric_ticks(ax,x=True,y=False,n=5)
        if column in {"R2","TOPSIS"}:ax.set_xlim(0,1.02)
    label_panels(axes)
    save_composite_figure(fig, "Fig03_validation_selection", axes)

    # Figure 4: final test predictions, temporal residuals, errors and baselines.
    fig, axes = plt.subplots(2, 2, figsize=(14.3, 9.85))
    fig.subplots_adjust(hspace=0.32, wspace=0.28)
    ax = axes[0, 0]
    for reactor in reactor_order:
        subset = predictions.loc[predictions["reactor_id"] == reactor]
        ax.scatter(
            subset["observed_mL"],
            subset["predicted_mL"],
            s=48,
            facecolors="none",
            edgecolors=[reactor_palette[reactor]],
            linewidths=1.35,
            alpha=0.80,
            label=reactor_label(reactor),
        )
    low = min(predictions["observed_mL"].min(), predictions["predicted_mL"].min())
    high = max(predictions["observed_mL"].max(), predictions["predicted_mL"].max())
    ax.fill_between([low, high], [low * 0.9, high * 0.9], [low * 1.1, high * 1.1], color=COLORS["blue"], alpha=0.08, zorder=0)
    ax.plot([low, high], [low, high], color=COLORS["grey"], lw=1.5, ls="--")
    ax.set_xscale("symlog", linthresh=100)
    ax.set_yscale("symlog", linthresh=100)
    style_axis(ax, r"Observed corrected gas rate (mL d$^{-1}$)", r"Predicted corrected gas rate (mL d$^{-1}$)")

    ax = axes[0, 1]
    for reactor in reactor_order:
        subset = predictions.loc[predictions["reactor_id"] == reactor]
        residual = subset["observed_mL"] - subset["predicted_mL"]
        ax.plot(subset[DATE_COL], residual, marker="o", ms=5.0, mfc="white", mew=1.2, lw=1.7, color=reactor_palette[reactor], label=reactor_label(reactor))
    ax.axhline(0, color=COLORS["ink"], lw=1.2, ls="--")
    ax.set_yscale("symlog", linthresh=100)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    style_axis(ax, "Evaluation date", r"Residual (mL d$^{-1}$)")

    ax = axes[1, 0]
    error_frame = predictions.assign(absolute_error=np.abs(predictions["observed_mL"] - predictions["predicted_mL"]))
    sns.violinplot(data=error_frame, x="reactor_id", y="absolute_error", order=reactor_order, hue="reactor_id", palette=reactor_palette, legend=False, inner=None, linewidth=0.8, cut=0, ax=ax)
    sns.boxplot(data=error_frame, x="reactor_id", y="absolute_error", order=reactor_order, width=0.18, showfliers=True,
                boxprops={"facecolor": "white", "edgecolor": COLORS["ink"], "linewidth": 1.2},
                medianprops={"color": COLORS["red"], "linewidth": 1.7}, whiskerprops={"color": COLORS["ink"], "linewidth": 1.1},
                capprops={"color": COLORS["ink"], "linewidth": 1.1}, ax=ax)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(reactor_order)))
    ax.set_xticklabels(reactor_tick_labels(reactor_order))
    style_axis(ax, "", r"Absolute error (mL d$^{-1}$)")

    ax = axes[1, 1]
    baselines = pd.read_csv(TABLE_DIR / "Table_S8_baselines.csv").sort_values("RMSE_mL_d")
    baseline_labels = baselines["model"].replace({"Selected ML model":"RF","Rolling-7":"Seven-record mean","Rolling-3":"Three-record mean"})
    ybase = np.arange(len(baselines))
    ax.hlines(ybase, 0, baselines["RMSE_mL_d"], color="#D6DDE2", lw=4)
    ax.scatter(baselines["RMSE_mL_d"], ybase, s=190, c=[COLORS["coral"] if name == "Selected ML model" else COLORS["grey"] for name in baselines["model"]], edgecolors="white", linewidths=1.4, zorder=3)
    ax.set_yticks(ybase); ax.set_yticklabels(baseline_labels); ax.invert_yaxis()
    style_axis(ax, r"Evaluation RMSE (mL d$^{-1}$)", ""); numeric_ticks(ax, x=True, y=False, n=5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.015), handletextpad=0.6, columnspacing=1.3)
    label_panels(axes)
    save_composite_figure(fig, "Fig04_test_prediction", axes)


records=pd.read_csv(ROOT/'data/analysis_records.csv',parse_dates=['date'])
pred=pd.read_csv(AUDIT_DIR/'test_predictions.csv',parse_dates=['date']).rename(
      columns={'observed_mL_d':'observed_mL','predicted_mL_d':'predicted_mL'})
assert np.allclose(records['gas_temperature_C'],records['air_temp_in_situ'])
assert np.isclose(np.mean((pred['observed_mL']-pred['predicted_mL'])**2)**.5,182.29,atol=.005)
draw_records(records,pred)

features=json.loads((ALE_DIR/'selection_results.json').read_text(encoding='utf8'))['chosen_ALE_features']
curves=pd.read_csv(ALE_DIR/'ALE_curves.csv')
dev=records[records.split.isin(['train','validation'])]
plt.rcdefaults()
plt.rcParams.update({'font.family':'Arial','font.size':12,'axes.labelsize':13,'axes.labelweight':'bold','xtick.labelsize':11.5,'ytick.labelsize':11.5,'axes.linewidth':1.5,'xtick.major.size':6,'ytick.major.size':6,'xtick.major.width':1.4,'ytick.major.width':1.4,'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':False})
labels={'biogas_roll7':r'Seven-record mean (mL d$^{-1}$)','biogas_roll3':r'Three-record mean (mL d$^{-1}$)','biogas_lag2':r'Lag 2 (mL d$^{-1}$)','daily_mean_air_temp_lag1':'Lagged mean air temperature (°C)','daily_vpd_lag1':'Lagged vapour-pressure deficit (kPa)'}
def draw(ax,version,f,letter):
    c=curves[(curves.version==version)&(curves.feature==f)&(curves.bins_requested==10)]
    s=dev[f].dropna();ax.axhline(0,color='#2B2B2B',lw=1,ls='--',zorder=0)
    ax.plot(c.x,c.ale_mL_d,color='#8491B4',marker='o',ms=5,lw=2.2)
    ax.plot(s,np.full(len(s),.025),'|',color='#4DBBD5',ms=5,alpha=.45,transform=ax.get_xaxis_transform())
    ax.set_xlabel(labels[f],labelpad=7);ax.set_ylabel(r'ALE (mL d$^{-1}$)',labelpad=7)
    ax.spines[['top','right']].set_visible(False);ax.grid(False)
    ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
    for tick in ax.get_xticklabels()+ax.get_yticklabels():tick.set_fontweight('bold')
    ax.text(-.1,1.075,f"({letter})",transform=ax.transAxes,fontweight="normal",fontsize=16)
    ax.margins(x=.03,y=.12)

fig,axes=plt.subplots(2,2,figsize=(12,8))
for i,f in enumerate(features):draw(axes.flat[i],'validation_predefined',f,chr(97+i))
fig.subplots_adjust(left=.095,right=.985,bottom=.10,top=.95,hspace=.455,wspace=.32)
align_outer_footprints(fig,axes)
export_file(fig,FIG/'image9')
if args.panels:export_subfigures(fig,axes,'Fig09_ALE')
plt.close(fig)
print("Fig. 9", flush=True)
