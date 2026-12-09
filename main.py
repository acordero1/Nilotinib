import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

import numpy as np

# WEEK 1

EXPECTED_ROWS = 2610 # research project explanatory PDF
EXPECTED_NILOTINIB = 85 # research project explanatory PDF

FREE_CMAX = 60.4 # blood concentration of the drug (in nM). p.2 Table 1

df = pd.read_csv("data/raw/mergedpatchclampdata-20160514.csv")

nilotinib = df[df["Drug"] == "Nilotinib"]

print(len(df) == EXPECTED_ROWS)
print(len(nilotinib) == EXPECTED_NILOTINIB)

print(nilotinib["Conc"].unique()) # four different concentrations of the drug that were tested in lab
print(nilotinib["channel"].unique()) # seven ion channels, of course hERG should be here
print(nilotinib["channel"].value_counts()) # make sure the counts across all channels add to EXPECTED_NILOTINIB
print(nilotinib["Units"].unique()) # verify units

print(nilotinib.isna().sum()) # check for empty values within data

print(nilotinib["block"].describe()) # all measurements for channel block
print(nilotinib.sort_values("block").head()) # smallest block values
print(nilotinib.sort_values("block").tail()) # largest block values

print(nilotinib.groupby(["channel", "Conc"]).size()) # groups data by channe and concentration

# WEEKS 2 & 3

channels = nilotinib["channel"].unique()
result = plt.subplots(2, 4, figsize=(14, 7)) # all 7 plots on one screen
fig = result[0]
axes = result[1]
axes = axes.flatten()

for i, channel in enumerate(channels):
    channel_data = nilotinib[nilotinib["channel"] == channel]

    summary = channel_data.groupby("Conc")["block"].agg(["mean", "std"]).reset_index()

    axes[i].scatter(channel_data["Conc"], channel_data["block"])
    axes[i].errorbar(summary["Conc"], summary["mean"], yerr=summary["std"], marker="o", capsize=4)
    axes[i].set_xscale("log")
    axes[i].set_title(channel)
    axes[i].set_xlabel("Nilotinib concentration (nM)")
    axes[i].set_ylabel("Block (%)")

axes[-1].axis("off")

plt.tight_layout()
plt.show()

### IK1 is basically flat until the greatest concentration. Thus, the concentration range did not get high enough to its IC50 value.
### Concentrations Calcium, IKs, Peak sodium, Kv4.3 yield higher block percentages than IK1, though not enough to see their IC50 values.
### Late sodium and especially hERG concentrations were high enough to identify their IC50 values.

# WEEK 4

ic50_results = {}

def hill_model(c, ic50):
    h = 1
    return (c ** h) / ((ic50 ** h) + (c ** h)) # hill coefficient = h

def hill_model_free(c, ic50, h):
    return (c ** h) / ((ic50 ** h) + (c ** h)) # hill coefficient = h

herg = nilotinib[nilotinib["channel"] == "hERG"]
c_hERG = herg["Conc"]
b_hERG = herg["block"] / 100
ic50_hERG = curve_fit(hill_model, c_hERG, b_hERG, bounds=(0, float("inf")))[0][0] # bounds ensure model never searches for a ic50 value that is physically impossible

avg_block = herg.groupby("Conc")["block"].mean() / 100
if avg_block.max() >= 0.5: # so we can, with some accuracy, identify ic50
    flag_hERG = "identified"
else:
    flag_hERG = "extrapolated"

# ic50_results["hERG"] = {"IC50":ic50_hERG, "Fit Flag":flag_hERG}
ic50_free_hERG = curve_fit(hill_model_free, c_hERG, b_hERG, p0=[ic50_hERG, 1], bounds=(0, float("inf")))[0][0]
h_free_hERG = curve_fit(hill_model_free, c_hERG, b_hERG, p0=[ic50_hERG, 1], bounds=(0, float("inf")))[0][1]

print(f"hERG IC50: {ic50_hERG} nM")
print(f"hERG IC50 (free h): {ic50_free_hERG} nM")
print(f"hERG free h: {h_free_hERG}")

x_fit = np.logspace(np.log10(c_hERG).min(), np.log10(c_hERG).max(), 200)
y_fit = hill_model(x_fit, ic50_hERG) * 100
plt.scatter(c_hERG, b_hERG * 100, label="Raw data")
plt.plot(x_fit, y_fit, label="Hill model fit")
plt.scatter(ic50_hERG, 50, label="IC50")
plt.xscale("log")
plt.xlabel("Nilotinib concentration (nM)")
plt.ylabel("Block (%)")
plt.title("hERG")
plt.legend()
plt.show()

predicted_hERG = hill_model(c_hERG, ic50_hERG)
residuals_hERG = b_hERG - predicted_hERG

for channel in channels:
    data = nilotinib[nilotinib["channel"] == channel]

    c = data["Conc"]
    b = data["block"] / 100

    ic50 = curve_fit(hill_model, c, b, bounds=(0, float("inf")))[0][0]
    predicted = hill_model(c, ic50)
    residuals = b - predicted

    ic50_free = curve_fit(hill_model_free, c, b, p0=[ic50, 1], bounds=(0, float("inf")))[0][0]
    h_free = curve_fit(hill_model_free, c, b, p0=[ic50, 1], bounds=(0, float("inf")))[0][1]

    avg_block = data.groupby("Conc")["block"].mean() / 100
    if avg_block.max() >= 0.5: # so we can, with some accuracy, identify ic50
        flag = "identified"
    else:
        flag = "extrapolated"

    ic50_results[channel] = {"IC50":ic50, "IC50 Free h":ic50_free, "Free h":h_free, "Fit Flag":flag}
    print(f"{channel} IC50 (fixed): {ic50} nM")
    print(f"{channel} IC50 (free h): {ic50_free} nM")
    print(f"{channel} free h: {h_free}")

print(ic50_results)

# WEEK 5
# herg_fit = ic50_results["hERG"]
# parameters = {
#     "channel" : "hERG",
#     "current" : "IKr",
#     "ic50" : herg_fit["IC50"],
#     "h" : 1,
#     "flag" : "Fit Flag"
# }

parameters = []

current_map = {
    "hERG": "IKr",
    "Calcium": "ICaL",
    "Peak sodium": "INa",
    "Late sodium": "INaL",
    "IKs": "IKs",
    "IK1": "IK1",
    "Kv4.3": "Ito",
}

for channel, current in current_map.items():
    fit = ic50_results[channel]
    parameters.append({
        "channel": channel,
        "current": current,
        "ic50": fit["IC50"],
        "h": 1,
        "flag": fit["Fit Flag"],
    })

parameter_table = pd.DataFrame(parameters)
print(parameter_table.to_string(index=False))

print(parameters)

parameter_table.to_csv("data/processed/nilotinib_parameters_v1.csv",index=False)

# check all blocks

doses = [0, 0.5 * FREE_CMAX, 60, 300, 1800, 6000]

prediction_rows = []
for parameter in parameters:
    for dose in doses:
        block = hill_model(dose, parameter["ic50"])
        prediction_rows.append({
            "current": parameter["current"],
            "concentration": dose,
            "block": block,
            "remaining": 1 - block
        })

predictions = pd.DataFrame(prediction_rows)
print(predictions.to_string(index=False))

for b in predictions["block"]:
    if not (0 <= b <= 1):
        raise ValueError(f"Block prediction out of range: {b}")

print("all block predictions are between 0 and 1")
predictions.to_csv("data/processed/nilotinib_predicted_block_v1.csv", index=False)


# highest exp concentration was only 6000 nM, but some of these results are extreme extrapolations, so likely not accurate
# hill equation is bounded between 0 and 1; bounds on ic50 parameter ensure this value is always positive
# monotonically increasing since derivaive is positive at all points

# fixed h and free h fits gave similar ic50 estimates for hERG and late sodium (the latter of which to a lesser degree of similarity). The rest of them changed substantially with freed Hill slopes, which makes sense since they were largely extrapolated (not interpolated) for ic50 values

# MEETING NOTES
# test your code with known value from the experiment to make sure your code is right
# compute error function by using local minimum of error function. quantify error!!!!! compare with other functions or something
# 2-3 slides


# WEEK 6

modes = ["herg_only", "multichannel"]

try:
    results = pd.read_csv("data/processed/week5_6_dose_response.csv")
except FileNotFoundError:
    print("waiting for Justin's simulation results")
    print("file: data/processed/week5_6_dose_response.csv")
else:
    required_columns = ["concentration_nM", "potassium_mM", "bcl_ms", "mode", "apd90_ms",
                        "steady_state_converged", "capture_failure", "repolarization_failure",
                        "beats_simulated", "apd90_range_last10_ms", "peak_calcium_range_last10_pct",
                        "capture_failures_last10", "repolarization_failures_last10", "outcome"]
    for column in required_columns:
        if column not in results.columns:
            raise ValueError(f"Missing column: {column}")

    for column in ["concentration_nM", "potassium_mM", "bcl_ms"]:
        results[column] = pd.to_numeric(results[column], errors="raise")
        if not np.isfinite(results[column]).all():
            raise ValueError(f"Missing or non-finite value in {column}")

    normal = results[(results["potassium_mM"] == 5.4) & (results["bcl_ms"] == 1000)].copy()
    print(f"Week 6 includes {len(normal)} rows at 5.4 mM potassium and BCL 1000 ms.")

    if normal.duplicated(["concentration_nM", "mode"]).any():
        raise ValueError("Duplicate dose and mode in the normal-potassium results")

    expected_conditions = [(0, "control")]
    for mode in modes:
        for dose in doses[1:]:
            expected_conditions.append((dose, mode))

    actual_conditions = list(zip(normal["concentration_nM"], normal["mode"]))
    for condition in expected_conditions:
        if condition not in actual_conditions:
            raise ValueError(f"Missing condition (dose, mode): {condition}")
    for condition in actual_conditions:
        if condition not in expected_conditions:
            raise ValueError(f"Unexpected condition (dose, mode): {condition}")

    normal["apd90_ms"] = pd.to_numeric(normal["apd90_ms"], errors="raise")
    for column in ["steady_state_converged", "capture_failure", "repolarization_failure"]:
        if not normal[column].isin([True, False]).all():
            raise ValueError(f"Missing or invalid true/false value in {column}")

    for column in ["beats_simulated", "apd90_range_last10_ms", "peak_calcium_range_last10_pct",
                   "capture_failures_last10", "repolarization_failures_last10"]:
        normal[column] = pd.to_numeric(normal[column], errors="raise")

    for column in ["beats_simulated", "capture_failures_last10", "repolarization_failures_last10"]:
        if not np.isfinite(normal[column]).all() or (normal[column] < 0).any():
            raise ValueError(f"Missing or invalid value in {column}")

    normal["analysis_status"] = ""
    for row in normal.index:
        if not normal.loc[row, "steady_state_converged"]:
            status = "unconverged"
        elif normal.loc[row, "capture_failure"] or normal.loc[row, "capture_failures_last10"] > 0:
            status = "capture_failure"
        elif normal.loc[row, "repolarization_failure"] or normal.loc[row, "repolarization_failures_last10"] > 0:
            status = "repolarization_failure"
        else:
            status = "success"
        normal.loc[row, "analysis_status"] = status

    successful = normal[normal["analysis_status"] == "success"]
    for column in ["apd90_ms", "apd90_range_last10_ms", "peak_calcium_range_last10_pct"]:
        if not np.isfinite(successful[column]).all():
            raise ValueError(f"Missing or non-finite {column} in a converged run")
    if (successful["apd90_ms"] <= 0).any():
        raise ValueError("Converged runs must have a positive APD90")
    if (successful["beats_simulated"] < 900).any():
        raise ValueError("Converged runs must have at least 900 pre-pacing beats")
    if ((successful["apd90_range_last10_ms"] < 0)
            | (successful["apd90_range_last10_ms"] >= 0.1)).any():
        raise ValueError("APD90 did not stabilize within 0.1 ms over the last 10 beats")
    if ((successful["peak_calcium_range_last10_pct"] < 0)
            | (successful["peak_calcium_range_last10_pct"] >= 0.1)).any():
        raise ValueError("Peak calcium did not stabilize within 0.1% over the last 10 beats")

    failed = normal[normal["analysis_status"] != "success"]
    normal["analysis_apd90_ms"] = normal["apd90_ms"]
    normal.loc[normal["analysis_status"] != "success", "analysis_apd90_ms"] = np.nan

    control = normal[normal["mode"] == "control"]
    if control.iloc[0]["analysis_status"] != "success":
        raise ValueError("The drug-free control needs review with Justin")
    control_apd90 = control.iloc[0]["analysis_apd90_ms"]

    normal["free_cmax_multiple"] = normal["concentration_nM"] / FREE_CMAX
    normal = normal.sort_values(["mode", "concentration_nM"])
    normal.to_csv("data/processed/nilotinib_week6_checked_v1.csv", index=False)

    print("All 11 expected conditions are present, with no duplicates.")
    print(f"Converged runs for plotting: {len(successful)}; runs needing review: {len(failed)}")
    print(normal[["mode", "concentration_nM", "apd90_ms", "analysis_status", "outcome"]].to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for i, mode in enumerate(modes):
        data = normal[normal["mode"] == mode].sort_values("concentration_nM")
        measured = data[data["concentration_nM"].isin([60, 300, 1800, 6000])]
        anchor = data[data["concentration_nM"] == 0.5 * FREE_CMAX]
        failed_mode = data[data["analysis_status"] != "success"]

        axes[i].plot(data["free_cmax_multiple"], data["analysis_apd90_ms"], color="tab:blue")
        axes[i].scatter(measured["free_cmax_multiple"], measured["analysis_apd90_ms"],
                        color="tab:blue", label="Measured assay doses")
        axes[i].scatter(anchor["free_cmax_multiple"], anchor["analysis_apd90_ms"],
                        color="tab:orange", marker="D", label="0.5 x free Cmax (below assay range)")
        axes[i].axhline(control_apd90, color="gray", linestyle="--", label="Shared 0 nM control")

        if len(failed_mode) > 0:
            axes[i].scatter(failed_mode["free_cmax_multiple"], [0.03] * len(failed_mode),
                            transform=axes[i].get_xaxis_transform(), color="red",
                            marker="x", label="Needs review (APD90 unavailable)")

        axes[i].set_xscale("log")
        axes[i].set_xlim(0.4, 120)
        axes[i].set_title(mode.replace("_", " "))
        axes[i].set_xlabel("Nilotinib concentration / free Cmax")
        axes[i].legend(fontsize=8)

    axes[0].set_ylabel("APD90 (ms)")
    fig.suptitle("Normal potassium (5.4 mM), BCL 1000 ms")
    if len(failed) > 0:
        fig.text(0.5, 0.01, "Runs needing review remain in the table and have no plotted APD90.", ha="center", fontsize=9)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig("data/processed/nilotinib_week6_apd90_v1.png", dpi=200)
    plt.show()

    # WEEK 7

    normal["delta_apd90_ms"] = normal["analysis_apd90_ms"] - control_apd90
    normal.to_csv("data/processed/nilotinib_week7_changes_v1.csv", index=False)

    comparison_rows = []
    for dose in doses[1:]:
        herg = normal[(normal["mode"] == "herg_only") & (normal["concentration_nM"] == dose)].iloc[0]
        multi = normal[(normal["mode"] == "multichannel") & (normal["concentration_nM"] == dose)].iloc[0]

        comparison_status = "success"
        if herg["analysis_status"] != "success" or multi["analysis_status"] != "success":
            comparison_status = "needs_review"

        row = {
            "concentration_nM": dose,
            "free_cmax_multiple": dose / FREE_CMAX,
            "dose_type": "measured_assay_dose",
            "herg_apd90_ms": herg["analysis_apd90_ms"],
            "multichannel_apd90_ms": multi["analysis_apd90_ms"],
            "herg_delta_apd90_ms": herg["delta_apd90_ms"],
            "multichannel_delta_apd90_ms": multi["delta_apd90_ms"],
            "multichannel_minus_herg_ms": multi["analysis_apd90_ms"] - herg["analysis_apd90_ms"],
            "herg_status": herg["analysis_status"],
            "multichannel_status": multi["analysis_status"],
            "comparison_status": comparison_status,
        }

        if dose == 0.5 * FREE_CMAX:
            row["dose_type"] = "below_assay_range"

        for channel, current in current_map.items():
            if channel != "hERG":
                measured_block = nilotinib[(nilotinib["channel"] == channel) & (nilotinib["Conc"] == dose)]
                row[f"{current}_measured_mean_block_percent"] = measured_block["block"].mean()

        comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv("data/processed/nilotinib_week7_comparison_v1.csv", index=False)
    print(comparison.to_string(index=False))
    print("negative multichannel minus hERG means shorter APD90 with multichannel block")
    print("measured non-hERG block columns are percentages; 30.2 nM has no assay observations")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for mode, color in zip(modes, ["tab:blue", "tab:orange"]):
        data = normal[normal["mode"] == mode].sort_values("concentration_nM")
        anchor = data[data["concentration_nM"] == 0.5 * FREE_CMAX]
        needs_review = data[data["analysis_status"] != "success"]

        axes[0].plot(data["free_cmax_multiple"], data["delta_apd90_ms"],
                     marker="o", color=color, label=mode.replace("_", " "))
        axes[0].scatter(anchor["free_cmax_multiple"], anchor["delta_apd90_ms"],
                        color=color, marker="D", s=60)
        if len(needs_review) > 0:
            axes[0].scatter(needs_review["free_cmax_multiple"], [0.03] * len(needs_review),
                            transform=axes[0].get_xaxis_transform(), color=color, marker="x")

    axes[0].axhline(0, color="gray", linestyle="--", label="Shared control")
    axes[0].set_title("Change from control")
    axes[0].set_ylabel("APD90 - control APD90 (ms)")
    axes[0].legend(fontsize=8)

    axes[1].plot(comparison["free_cmax_multiple"], comparison["multichannel_minus_herg_ms"],
                 marker="o", color="tab:blue", label="Multichannel minus hERG-only")
    anchor = comparison[comparison["concentration_nM"] == 0.5 * FREE_CMAX]
    axes[1].scatter(anchor["free_cmax_multiple"], anchor["multichannel_minus_herg_ms"],
                    color="tab:blue", marker="D", s=60)
    needs_review = comparison[comparison["comparison_status"] != "success"]
    if len(needs_review) > 0:
        axes[1].scatter(needs_review["free_cmax_multiple"], [0.03] * len(needs_review),
                        transform=axes[1].get_xaxis_transform(), color="red",
                        marker="x", label="Comparison unavailable")
    axes[1].axhline(0, color="gray", linestyle="--")
    axes[1].set_title("Matched-dose comparison")
    axes[1].set_ylabel("Multichannel - hERG-only APD90 (ms)")
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(0.4, 120)
        ax.set_xlabel("Nilotinib concentration / free Cmax")

    fig.suptitle("Normal potassium (5.4 mM), BCL 1000 ms")
    fig.text(0.5, 0.01, "Diamonds mark 30.2 nM (below assay range). Crosses flag unavailable values and have no APD90 magnitude.",
             ha="center", fontsize=8)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig("data/processed/nilotinib_week7_comparison_v1.png", dpi=200)
    plt.show()
