# Generate figures for Chapter 4
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
import cartopy.crs as ccrs
import numpy as np
import pickle
from safepython.PAWN_pmf import pawn_plot_pmf, pawn_plot_pmf_by_input

import config
from sampling import EpistemicSamples
from precompute_samples import load_precomputed
from utility import compute_utilities
from modified_pawn import encode_Xe_numeric, compute_pawn_indices, plot_pawn_bargraph
import run_modified_pawn_all_locs as rpa
import run_voi_all_locs as run_voi
from voi import compute_all_evppi, plot_smoothing_estimator

# ---- Load samples ----
samples = load_precomputed()

# Get lat lons for mapping
latitudes = samples["lat"]
longitudes = samples["lon"]

# ---- Load PAWN results ----
pawn_results = rpa.load_pawn_results("pawn_results.npz")

# ---- Load VoI results ----
voi_results = run_voi.load_voi_results("voi_results_it0.npz")

# ---- Plotting set-up ----
# Set up colors for plotting
cols = ListedColormap(config.DECISION_COLORS)

# Input labels
risk_inputs = config.X_E_LABELS[:5]
decision_inputs = config.X_E_LABELS[5:]

# ---- Map of optimal decision under uncertainty ----
# Using the precomputed samples, plot the optimal decision under uncertainty for each location

# For each location, find the decision with the lowest mean Y_e
mean_Y_e = samples["Y_e_all"].mean(axis=1)  # shape (n_locations, n_decisions)
optimal_decision_indices = mean_Y_e.argmin(axis=1)  # shape (n_locations,)

# Create a map of the optimal decision under uncertainty
# Using latitude and longitude values from samples
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
scatter = ax.scatter(longitudes, latitudes, c=optimal_decision_indices, s=10, cmap=cols)
# ax.set_title("Optimal Decision under Uncertainty")
ax.legend(handles=scatter.legend_elements()[0], labels=config.DECISION_NAMES)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.coastlines(linewidth=0.5)
plt.savefig(config.FIGURES_DIR / "optimal_decision_uncertainty_map.png")
plt.show()

# ---- Map of percentage optimality for each decision ----
# For each location, compute the percentage of the 10,000 samples where each decision is optimal
percentages_array = np.zeros((len(samples["location_indices"]), config.N_DECISIONS))
for loc in range(len(samples["location_indices"])):
    loc_samples = samples["Y_e_all"][loc]  # shape (n_samples, n_decisions)
    optimal_decisions = loc_samples.argmin(axis=1)  # shape (n_samples,)
    counts = np.bincount(optimal_decisions, minlength=config.N_DECISIONS)
    percentages = 100 * counts / samples["n_samples"]
    percentages_array[loc] = percentages

fig = plt.figure(figsize=(18, 9))
for d in range(config.N_DECISIONS):
    ax = fig.add_subplot(2, 3, d + 1, projection=ccrs.PlateCarree())
    sc = ax.scatter(longitudes, latitudes, c=percentages_array[:, d], cmap="Greens", s=10, vmin=0, vmax=100)
    ax.set_title(f"({chr(97 + d)})")
    ax.coastlines(linewidth=0.5)
    cbar = plt.colorbar(sc, ax=ax, shrink = 0.8)
    cbar.set_label(f"Decision {d + 1}: % optimal")
plt.tight_layout()
# plt.savefig(config.FIGURES_DIR / "percentage_optimality_map.png")
plt.show()

# ---- Histograms of Y_e(d) for selected locations ----
# For 3 locations, plot histograms of Y_e(d) for each decision
fig = plt.figure(figsize=(15, 5))
for i, location_index in enumerate(config.LOCATION_INDICES):  # London, Lake District, Scotland
    samples_for_location = {
        "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
        "Y_e": samples['Y_e_all'][location_index],
        "location_index": location_index,
        "n_samples": samples["n_samples"],
    }
    samples_for_location = EpistemicSamples(**samples_for_location)
    ax = fig.add_subplot(1, 3, i + 1)
    for d in range(config.N_DECISIONS):
        ax.hist(samples_for_location.Y_e[:, d], bins=30, color = cols(d), alpha=0.5, label=config.DECISION_LABELS[d])
        ax.axvline(samples_for_location.Y_e[:, d].mean(), linestyle="--", color=cols(d))
    ax.set_xlabel("Y_e(d)")
    ax.set_ylabel("Count")
    ax.set_title(f"({chr(97 + i)})")
    ax.legend()
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "Ye_distribution_histograms.png")
plt.show()

# Investigation into why there is a bimodal distribution in location 3:
location_index = 1460
samples_for_location = {
    "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
    "Y_e": samples['Y_e_all'][location_index],
    "location_index": location_index,
    "n_samples": samples["n_samples"],
}
samples_for_location = EpistemicSamples(**samples_for_location)

# For location 3, split up the plot by SSPs
# with the same x-axis limits for all SSP subplots
fig = plt.figure(figsize=(15, 5))
for i, ssp in enumerate(config.SSP_OPTS):
    ax = fig.add_subplot(2, 3, i + 1)
    for d in range(config.N_DECISIONS):
        ax.hist(samples_for_location.Y_e[samples_for_location.X_e['SSP'] == ssp, d], bins=30, color = cols(d), alpha=0.5, label=config.DECISION_LABELS[d])
        ax.axvline(samples_for_location.Y_e[samples_for_location.X_e['SSP'] == ssp, d].mean(), linestyle="--", color=cols(d))
        ax.set_title(f"{ssp} SSP")
    ax.set_xlim(samples_for_location.Y_e.min(), samples_for_location.Y_e.max())
plt.show()

# Specifically for SSP5, determine what drives the bimodal distribution
# Split by levels of warming value
samples_for_location_ssp5 = {
    "X_e": {key: samples['X_e'][key][samples['X_e']['SSP'] == '5'] for key in config.X_E_LABELS},
    "Y_e": samples['Y_e_all'][location_index][samples['X_e']['SSP'] == '5'],
    "location_index": location_index,
    "n_samples": samples["n_samples"],
}
samples_for_location_ssp5 = EpistemicSamples(**samples_for_location_ssp5)

fig = plt.figure(figsize=(15, 5))
for i, wl in enumerate(config.WARMING_OPTS):
    ax = fig.add_subplot(2,1,i+1)
    for d in range(config.N_DECISIONS):
        ax.hist(samples_for_location_ssp5.Y_e[samples_for_location_ssp5.X_e['Warming level'] == wl, d], bins=30, color = cols(d), alpha=0.5, label=config.DECISION_LABELS[d])
        ax.axvline(samples_for_location_ssp5.Y_e[samples_for_location_ssp5.X_e['Warming level'] == wl, d].mean(), linestyle="--", color=cols(d))
        ax.set_title(f"{wl} warming level")
    ax.set_xlim(samples_for_location_ssp5.Y_e.min(), samples_for_location_ssp5.Y_e.max())
plt.show()

# For location 3, split up the plot by levels of vuln2
fig = plt.figure(figsize=(15, 5))
for i, v2 in enumerate(config.VULN2_OPTS):
    ax = fig.add_subplot(3,1,i+1)
    for d in range(config.N_DECISIONS):
        ax.hist(samples_for_location.Y_e[samples_for_location.X_e['Vulnerability parameter 2'] == v2, d], bins=30, color = cols(d), alpha=0.5, label=config.DECISION_LABELS[d])
        ax.axvline(samples_for_location.Y_e[samples_for_location.X_e['Vulnerability parameter 2'] == v2, d].mean(), linestyle="--", color=cols(d))
        ax.set_title(f"{v2} vulnerability parameter 2")
plt.show()

# ---- Modified PAWN: Plot PMFs for three locations x each epistemic input ----
# Use the SAFE helper for each location, then move its 10 PMF axes into the
# single 6x5 composite figure. This avoids re-implementing the PMF logic while
# still producing one combined layout rather than three standalone figures.
# combined_fig = plt.figure(figsize=(18, 12))
# outer_grid = combined_fig.add_gridspec(6, 5)

# for loc_block, location_index in enumerate(config.LOCATION_INDICES):
#     samples_for_location = {
#         "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
#         "Y_e": samples['Y_e_all'][location_index],
#         "location_index": location_index,
#         "n_samples": samples["n_samples"],
#     }
#     X_numeric = encode_Xe_numeric(samples_for_location["X_e"])
#     utilities = compute_utilities(samples_for_location["Y_e"])
#     Y = np.argmax(utilities, axis=1).astype(float)

#     pawn_plot_pmf(
#         X=X_numeric,
#         Y=Y,
#         n=config.PAWN_N_CONDITIONING_INTERVALS,
#         n_col=5,
#         cbar=False,
#         labelinput=config.X_E_SHORT_LABELS,
#         Y_Label="Optimal decision",
#     )
#     loc_fig = plt.gcf()

#     for ax_index, ax in enumerate(list(loc_fig.axes)):
#         row = ax_index // 5
#         col = ax_index % 5
#         slot = outer_grid[loc_block * 2 + row, col]
#         loc_fig.delaxes(ax)
#         combined_fig.add_axes(ax)
#         ax.set_position(slot.get_position(combined_fig))
#         ax.set_title(f"{config.X_E_SHORT_LABELS[ax_index]}\nloc {location_index}")

#     plt.close(loc_fig)

# combined_fig.tight_layout(rect=[0, 0, 1, 0.97])
# plt.show()

# ---- Modified PAWN: PMF figures for each location saved separately ----
# pawn_plot_pmf creates its own figure and uses Matplotlib's default size.
# Set the intended size explicitly for these standalone 5x2 PMF plots.
plt.rcParams["figure.figsize"] = (15, 8)

# Set the tick labels for the colorbar:
cbar_labels = [
        ['U', 'BC', 'CF'],
        None,
        ['1', '2', '5'],
        None,
        None,
        None,
        None,
        None,
        None,
        None]

location_index = config.LOCATION_INDICES[0]  # London
samples_for_location = {
    "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
    "Y_e": samples['Y_e_all'][location_index],
    "location_index": location_index,
    "n_samples": samples["n_samples"],
}
X_numeric = encode_Xe_numeric(samples_for_location["X_e"])
utilities = compute_utilities(samples_for_location["Y_e"])
Y = np.argmax(utilities, axis=1).astype(float)

YF, FU, FC, xc = pawn_plot_pmf(
    X=X_numeric,
    Y=Y,
    n_col=5,
    n=config.PAWN_N_CONDITIONING_INTERVALS,
    cbar=True,
    labelinput=config.X_E_SHORT_LABELS,
    Y_Label="Optimal decision",
    cbar_ticklabels=cbar_labels
)
# Add 1 to all x-axis tick labels since decisions are 1-indexed
for ax in plt.gcf().axes:
    if ax.get_label() != "<colorbar>":
        ax.set_xticks(ticks=range(config.N_DECISIONS), labels=range(1, 1 + config.N_DECISIONS))

# plt.savefig(config.FIGURES_DIR / "london_pmf.png")
plt.show()

# Figure with line plots of the PMFs for each input, for London
pawn_plot_pmf_by_input(
    YF, FU, FC, xc, n_col=2,
    X_Labels=config.X_E_SHORT_LABELS,
    X_ticklabels=cbar_labels,
    colors=config.DECISION_COLORS,
    colorbar_label = "Optimal decision",
    colorbar_ticklabels=["1", "2", "3"]
)

# plt.savefig(config.FIGURES_DIR / "london_pmf_by_input.png")
plt.show()

# Lake District:
location_index = config.LOCATION_INDICES[1]  # Lake District
samples_for_location = {
    "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
    "Y_e": samples['Y_e_all'][location_index],
    "location_index": location_index,
    "n_samples": samples["n_samples"],
}
X_numeric = encode_Xe_numeric(samples_for_location["X_e"])
utilities = compute_utilities(samples_for_location["Y_e"])
Y = np.argmax(utilities, axis=1).astype(float)

YF, FU, FC, xc = pawn_plot_pmf(
    X=X_numeric,
    Y=Y,
    n_col=5,
    n=config.PAWN_N_CONDITIONING_INTERVALS,
    cbar=True,
    labelinput=config.X_E_SHORT_LABELS,
    Y_Label="Optimal decision",
    cbar_ticklabels=cbar_labels
)
# Add 1 to all x-axis tick labels since decisions are 1-indexed
for ax in plt.gcf().axes:
    if ax.get_label() != "<colorbar>":
        ax.set_xticks(ticks=range(config.N_DECISIONS), labels=range(1, 1 + config.N_DECISIONS))

# plt.savefig(config.FIGURES_DIR / "lakedistrict_pmf.png")
plt.show()

# Figure with line plots of the PMFs for each input, for Lake District
pawn_plot_pmf_by_input(
    YF, FU, FC, xc, n_col=2,
    X_Labels=config.X_E_SHORT_LABELS,
    X_ticklabels=cbar_labels,
    colors=config.DECISION_COLORS,
    colorbar_label = "Optimal decision",
    colorbar_ticklabels=["1", "2", "3"]
)
plt.savefig(config.FIGURES_DIR / "lakedistrict_pmf_by_input.png")
plt.show()

# Scotland:
location_index = config.LOCATION_INDICES[2]  # Scotland
samples_for_location = {
    "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
    "Y_e": samples['Y_e_all'][location_index],
    "location_index": location_index,
    "n_samples": samples["n_samples"],
}
X_numeric = encode_Xe_numeric(samples_for_location["X_e"])
utilities = compute_utilities(samples_for_location["Y_e"])
Y = np.argmax(utilities, axis=1).astype(float)

YF, FU, FC, xc = pawn_plot_pmf(
    X=X_numeric,
    Y=Y,
    n_col=5,
    n=config.PAWN_N_CONDITIONING_INTERVALS,
    cbar=True,
    labelinput=config.X_E_SHORT_LABELS,
    Y_Label="Optimal decision",
    cbar_ticklabels=cbar_labels
)
# Add 1 to all x-axis tick labels since decisions are 1-indexed
for ax in plt.gcf().axes:
    if ax.get_label() != "<colorbar>":
        ax.set_xticks(ticks=range(config.N_DECISIONS), labels=range(1, 1 + config.N_DECISIONS))

# plt.savefig(config.FIGURES_DIR / "scotland_pmf.png")
plt.show()

# Figure with line plots of the PMFs for each input, for Scotland
pawn_plot_pmf_by_input(
    YF, FU, FC, xc, n_col=2,
    X_Labels=config.X_E_SHORT_LABELS,
    X_ticklabels=cbar_labels,
    colors=config.DECISION_COLORS,
    colorbar_label = "Optimal decision",
    colorbar_ticklabels=["1", "2", "3"]
)
plt.savefig(config.FIGURES_DIR / "scotland_pmf_by_input.png")
plt.show()

# ---- Modified PAWN: Barplot of PAWN sensitivity indices for each epistemic input ----
# For 3 locations, compute the modified PAWN indices and plot them
# In a 3 panel figure
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, location_index in enumerate(config.LOCATION_INDICES):  # London, Lake District, Scotland
    samples_for_location = {
        "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
        "Y_e": samples['Y_e_all'][location_index],
        "location_index": location_index,
        "n_samples": samples["n_samples"]
    }
    samples_for_location = EpistemicSamples(**samples_for_location)
    pawn_indices = compute_pawn_indices(samples_for_location)
    ax = plot_pawn_bargraph(pawn_indices, location_index=location_index, dummy=True, ax=axes[i])
    ax.set_xticks(ticks = range(len(config.X_E_SHORT_LABELS)),
                  labels = config.X_E_SHORT_LABELS)
    ax.set_ylim(0, 0.3)
    ax.set_title(f"({chr(97 + i)})")
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "pawn_bargraphs.png")
plt.show()

# ---- Modified PAWN: map of PAWN sensitivity index for all inputs across all locations ----

fig = plt.figure(figsize=(18,8))
for i, input_i in enumerate(pawn_results['labels']):
    ax = fig.add_subplot(2, 5, i + 1, projection=ccrs.PlateCarree())
    scatter = ax.scatter(longitudes, latitudes, c=pawn_results['max_dist_mean'][:, i], s=10, cmap="Blues", vmin=0, vmax=0.25)
    ax.set_title(f"({chr(97 + i)})")
    ax.coastlines(linewidth=0.5)
    cbar = plt.colorbar(scatter, ax=ax, shrink = 0.8)
    cbar.set_label(f"$S_i$ for {pawn_results['labels'][i]}")
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "pawn_maps.png")
plt.show()

# ---- VoI: Loess smoothing plots for Lake District ----
loc_index = config.LOCATION_INDICES[1]

# Pull samples for the Lake District
samples_for_location = {
    "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
    "Y_e": samples['Y_e_all'][loc_index],
    "location_index": loc_index,
    "n_samples": samples["n_samples"],
}
samples_for_location = EpistemicSamples(**samples_for_location)

# First, plot for the risk-related inputs:
# Create a 3x5 figure
fig, axes = plt.subplots(3, 5, figsize=(20, 6))
panel_label = 0

for row_idx in range(3):
    # Determine which decision (0, 1, or 2)
    decision_idx = row_idx % 3
    
    for col_idx, input_label in enumerate(risk_inputs):
        ax = axes[row_idx, col_idx]
        plot_smoothing_estimator(
            samples_for_location,
            input_label,
            location_index=loc_index,
            ax=ax,
            decision_index=decision_idx,
        )
        # Add panel label
        ax.text(-0.3, 1.05, f"({chr(97 + panel_label)})", transform=ax.transAxes,
                fontsize=11, fontweight='bold', va='bottom', ha='right')
        panel_label += 1

plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "voi_conditionalexp_lake_district.png")
plt.show()

# Now the decision-related inputs
fig, axes = plt.subplots(3, 5, figsize=(20, 6))
panel_label = 0

for row_idx in range(3):
    # Determine which decision (0, 1, or 2)
    decision_idx = row_idx % 3
    
    for col_idx, input_label in enumerate(decision_inputs):
        ax = axes[row_idx, col_idx]
        plot_smoothing_estimator(
            samples_for_location,
            input_label,
            location_index=loc_index,
            ax=ax,
            decision_index=decision_idx,
        )
        # Add panel label
        ax.text(-0.3, 1.05, f"({chr(97 + panel_label)})", transform=ax.transAxes,
                fontsize=11, fontweight='bold', va='bottom', ha='right')
        panel_label += 1

plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "voi_smoothing_lake_district.png")
plt.show()

# # ---- VoI: barplot of VoI values in all 3 locations ----
# # In a 3 panel figure
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# for i, location_index in enumerate(config.LOCATION_INDICES):  # London, Lake District, Scotland
#     samples_for_location = {
#         "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
#         "Y_e": samples['Y_e_all'][location_index],
#         "location_index": location_index,
#         "n_samples": samples["n_samples"]
#     }
#     samples_for_location = EpistemicSamples(**samples_for_location)
#     voi_results = compute_all_evppi(samples_for_location)
#     voi_vals = [r['evppi'] for r in voi_results]
#     # Confidence intervals for the bootstrapped EVPPI
#     evppi_ci_low = [r['evppi_ci_low'] for r in voi_results]
#     evppi_ci_high = [r['evppi_ci_high'] for r in voi_results]

#     ax = axes[i]
#     x = np.arange(len(config.X_E_SHORT_LABELS))
#     ax.bar(x, voi_vals, yerr=[np.array(voi_vals) - np.array(evppi_ci_low), np.array(evppi_ci_high) - np.array(voi_vals)], capsize=5)
#     ax.set_xticks(x)
#     ax.set_xticklabels(config.X_E_SHORT_LABELS, rotation=45, ha="right")
#     ax.set_ylabel("Value of information")
#     ax.set_title(f"({chr(97 + i)})")
# plt.tight_layout()
# plt.savefig(config.FIGURES_DIR / "voi_bargraphs.png")
# plt.show()

# # ---- VoI: barplot of probability of decision change in all 3 locations ----
# # In a 3 panel figure
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# for i, location_index in enumerate(config.LOCATION_INDICES):  # London, Lake District, Scotland
#     samples_for_location = {
#         "X_e": {key: samples['X_e'][key] for key in config.X_E_LABELS},
#         "Y_e": samples['Y_e_all'][location_index],
#         "location_index": location_index,
#         "n_samples": samples["n_samples"]
#     }
#     samples_for_location = EpistemicSamples(**samples_for_location)
#     voi_results = compute_all_evppi(samples_for_location)
#     dc_vals = [r['prob_change'] for r in voi_results]
#     # Confidence intervals for the bootstrapped probability of decision change
#     pc_ci_low = [r['pc_ci_low'] for r in voi_results]
#     pc_ci_high = [r['pc_ci_high'] for r in voi_results]

#     ax = axes[i]
#     x = np.arange(len(config.X_E_SHORT_LABELS))
#     ax.bar(x, dc_vals, yerr=[np.array(dc_vals) - np.array(pc_ci_low), np.array(pc_ci_high) - np.array(dc_vals)], capsize=5)
#     ax.set_xticks(x)
#     ax.set_xticklabels(config.X_E_SHORT_LABELS, rotation=45, ha="right")
#     ax.set_ylabel("Probability of decision change")
#     ax.set_title(f"({chr(97 + i)})")
# plt.tight_layout()
# plt.savefig(config.FIGURES_DIR / "dc_bargraphs.png")
# plt.show()

# ---- VoI: combined barplots of both information value and probability of decision change ----
cache_path = config.FIGURES_DIR / "voi_bootstrap_results.pkl"

# ---- Compute once (slow: bootstrap) ----
# results = []
# for location_index in config.LOCATION_INDICES:
#     s = EpistemicSamples(
#         X_e={key: samples["X_e"][key] for key in config.X_E_LABELS},
#         Y_e=samples["Y_e_all"][location_index],
#         location_index=location_index,
#         n_samples=samples["n_samples"],
#     )
#     results.append(compute_all_evppi(s, bootstrap=True))   # list of dicts, one per input

# with open(cache_path, "wb") as f:
#     pickle.dump(results, f)

# To re-plot later without recomputing:
with open(cache_path, "rb") as f:
    results = pickle.load(f)

# Plots
def yerr(vals, lo, hi):
    vals, lo, hi = (np.asarray(a, dtype=float) for a in (vals, lo, hi))
    return np.array([np.maximum(vals - lo, 0), np.maximum(hi - vals, 0)])  # must be non-negative

def barplot_with_ci(results, val_key, lo_key, hi_key, ylabel, filename, ylim=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))   # no sharing: each panel has its own y-axis
    x = np.arange(len(config.X_E_SHORT_LABELS))
    for j, res in enumerate(results):
        vals = [r[val_key] for r in res]
        lo = [r[lo_key] for r in res]
        hi = [r[hi_key] for r in res]
        ax = axes[j]
        ax.bar(x, vals, yerr=yerr(vals, lo, hi), capsize=5)
        ax.set_xticks(x)
        ax.set_xticklabels(config.X_E_SHORT_LABELS, rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({chr(97 + j)})")
        if ylim is not None:
            ax.set_ylim(*ylim)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / filename, dpi=300)
    plt.show()

# Value of information
barplot_with_ci(results, "evppi", "evppi_ci_low", "evppi_ci_high",
                "Value of information", "voi_bargraphs.png", ylim=(0,))

# Probability of decision change
barplot_with_ci(results, "prob_change", "pc_ci_low", "pc_ci_high",
                "Probability of decision change", "dc_bargraphs.png", ylim=(0, 1))

# ---- VoI: map of VoI for all inputs across all locations ----
# Get min and max VoI value for setting the color scale
min_evppi = np.min(voi_results['evppi']) # -2531.767767497804
max_evppi = np.max(voi_results['evppi']) # -2531.767767497804
fig = plt.figure(figsize=(18,8))
for i, input_i in enumerate(voi_results['labels']):
    ax = fig.add_subplot(2, 5, i + 1, projection=ccrs.PlateCarree())
    scatter = ax.scatter(longitudes, latitudes, c=voi_results['evppi'][:, i], s=10, cmap="Blues", norm=LogNorm(vmin=0.0001, vmax=583000))
    ax.set_title(f"({chr(97 + i)})")
    ax.coastlines(linewidth=0.5)
    cbar = plt.colorbar(scatter, ax=ax, shrink = 0.8)
    cbar.set_label(f"$V_{{X_i}}$ for {voi_results['labels'][i]}")
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "voi_maps.png")
plt.show()

# ---- VoI: map of DC for all inputs across all locations ----
# Get min and max probability of decision change for setting the color scale
min_pc = np.min(voi_results['prob_change']) # 0%
max_pc = np.max(voi_results['prob_change']) # 66.89%
fig = plt.figure(figsize=(18,8))
for i, input_i in enumerate(voi_results['labels']):
    ax = fig.add_subplot(2, 5, i + 1, projection=ccrs.PlateCarree())
    scatter = ax.scatter(longitudes, latitudes, c=voi_results['prob_change'][:, i], s=10, cmap="Blues", vmin=0, vmax = 0.7)
    ax.set_title(f"({chr(97 + i)})")
    ax.coastlines(linewidth=0.5)
    cbar = plt.colorbar(scatter, ax=ax, shrink = 0.8)
    cbar.set_label(f"$DC$ for {voi_results['labels'][i]}")
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "dc_maps.png")
plt.show()

# ---- PAWN vs. VoI: scatter plot of S_i vs. VoI for all locations ----
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
latitudes = np.asarray(voi_results['lat'])
# color_norm = plt.Normalize(vmin=latitudes.min(), vmax=latitudes.max())
for i, input_i in enumerate(voi_results['labels']):
    ax = axes.flat[i]
    scatter = ax.scatter(pawn_results['max_dist_mean'][:, i],
                         voi_results['evppi'][:, i],
                        #  c=latitudes,
                        #  cmap="viridis",
                        #  norm=color_norm,
                         s=10, alpha=1.0)
    # ax.set_yscale('log')
    ax.set_title(f"({chr(97 + i)})")
    ax.set_xlabel(f"$S_i$ for {voi_results['labels'][i]}")
    ax.set_ylabel(f"$V_{{X_i}}$ for {voi_results['labels'][i]}")
# cbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
# cbar.set_label("Latitude")
# plt.tight_layout(rect=[0, 0, 0.85, 1])
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "voi_vs_pawn.png")
plt.show()

# ---- PAWN vs. VoI: scatter plot of S_i vs. DC for all locations ----
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
latitudes = np.asarray(voi_results['lat'])
# color_norm = plt.Normalize(vmin=latitudes.min(), vmax=latitudes.max())
for i, input_i in enumerate(voi_results['labels']):
    ax = axes.flat[i]
    scatter = ax.scatter(pawn_results['max_dist_mean'][:, i],
                         voi_results['prob_change'][:, i],
                        #  c=latitudes,
                        #  cmap="viridis",
                        #  norm=color_norm,
                         s=10,
                         alpha=1.0)
    # ax.set_yscale('log')
    ax.set_title(f"({chr(97 + i)})")
    ax.set_xlabel(f"$S_i$ for {voi_results['labels'][i]}")
    ax.set_ylabel(f"$DC_{{X_i}}$ for {voi_results['labels'][i]}")
# cbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
# cbar.set_label("Latitude")
# plt.tight_layout(rect=[0, 0, 0.85, 1])
plt.tight_layout()
plt.savefig(config.FIGURES_DIR / "dc_vs_pawn.png")
plt.show()