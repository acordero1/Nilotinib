from pathlib import Path
import warnings
import hashlib
import shutil

import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit, OptimizeWarning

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

    # WEEK 8

    potassium_pilot_passed = None
    potassium_levels = [5.4]
    if potassium_pilot_passed is True:
        potassium_levels.append(3.0)
    if potassium_pilot_passed is None:
        print("low-potassium pilot outcome is unverified; auditing the normal-potassium core")

    grid = results[results["bcl_ms"] == 1000].copy()
    expected_grid = []
    for potassium in potassium_levels:
        expected_grid.append((potassium, 0, "control"))
        for mode in modes:
            for dose in doses[1:]:
                expected_grid.append((potassium, dose, mode))

    observed_grid = list(zip(grid["potassium_mM"], grid["concentration_nM"], grid["mode"]))
    grid_conditions = expected_grid.copy()
    for condition in observed_grid:
        if condition not in grid_conditions:
            grid_conditions.append(condition)

    grid_rows = []
    for potassium, dose, mode in grid_conditions:
        condition = (potassium, dose, mode)
        count = observed_grid.count(condition)
        grid_status = "present"
        if condition not in expected_grid:
            grid_status = "outside_confirmed_core"
        elif count == 0:
            grid_status = "missing"
        if count > 1:
            grid_status = "duplicate"

        grid_rows.append({
            "potassium_mM": potassium,
            "concentration_nM": dose,
            "mode": mode,
            "row_count": count,
            "expected_in_core": condition in expected_grid,
            "grid_status": grid_status,
            "potassium_pilot_status": "unverified" if potassium_pilot_passed is None else potassium_pilot_passed,
        })

    grid_audit = pd.DataFrame(grid_rows)
    grid_audit.to_csv("data/processed/nilotinib_week8_grid_audit_v1.csv", index=False)
    print(grid_audit.to_string(index=False))

    if "trace_file" not in grid.columns:
        raise ValueError("Week 8 requires the trace_file column from the simulation output")

    audit_rows = []
    blind_order = grid.sample(frac=1, random_state=8).reset_index(drop=True)
    for i, run in blind_order.iterrows():
        issues = []
        if run["capture_failure"] and run["repolarization_failure"]:
            issues.append("both final-beat failure flags are set")
        for column in ["capture_failures_last10", "repolarization_failures_last10"]:
            count = run[column]
            if not np.isfinite(count) or count < 0 or count > 10 or count != int(count):
                issues.append(f"invalid {column}")

        reported_outcome = run["outcome"]
        if not run["steady_state_converged"]:
            summary_status = "unconverged"
        elif run["capture_failure"] or run["repolarization_failure"]:
            summary_status = "final_beat_failure"
        elif run["capture_failures_last10"] > 0 or run["repolarization_failures_last10"] > 0:
            summary_status = "recent_failures"
        elif not np.isfinite(run["apd90_ms"]) or run["apd90_ms"] <= 0:
            summary_status = "invalid_apd90"
        else:
            summary_status = "converged_apd90"
        if run["steady_state_converged"] and reported_outcome != "steady_state":
            issues.append("convergence flag and outcome need review")
        if not run["steady_state_converged"] and reported_outcome == "steady_state":
            issues.append("convergence flag and outcome disagree")

        review_id = f"trace_{i + 1:02d}"
        trace_status = "missing"
        trace_plot = ""
        trace_name = run["trace_file"]
        if pd.notna(trace_name) and str(trace_name).strip():
            trace_path = Path(str(trace_name))
            candidates = [trace_path, Path("data/processed") / trace_path,
                          Path("data/processed/traces") / trace_path,
                          Path("data/raw") / trace_path, Path("data/traces") / trace_path]
            for candidate in candidates:
                if candidate.is_file():
                    trace_path = candidate
                    trace_status = "found"
                    break

            if trace_status == "found":
                try:
                    trace = pd.read_csv(trace_path)
                    if "time_ms" not in trace.columns or "voltage_mV" not in trace.columns:
                        trace_status = "needs_time_ms_and_voltage_mV_columns"
                    else:
                        time = pd.to_numeric(trace["time_ms"], errors="raise")
                        voltage = pd.to_numeric(trace["voltage_mV"], errors="raise")
                        if len(trace) < 2 or not np.isfinite(time).all() or not np.isfinite(voltage).all():
                            trace_status = "invalid_trace_values"
                        elif not (time.diff().iloc[1:] > 0).all():
                            trace_status = "time_not_strictly_increasing"
                        else:
                            plot_folder = Path("data/processed/nilotinib_week8_blind_traces")
                            plot_folder.mkdir(exist_ok=True)
                            trace_plot = str(plot_folder / f"{review_id}.png")
                            trace_fig, trace_ax = plt.subplots(figsize=(8, 4))
                            trace_ax.plot(time, voltage)
                            trace_ax.set_title(review_id)
                            trace_ax.set_xlabel("Time (ms)")
                            trace_ax.set_ylabel("Voltage (mV)")
                            trace_fig.tight_layout()
                            trace_fig.savefig(trace_plot, dpi=200)
                            plt.close(trace_fig)
                            trace_status = "ready_for_blind_review"
                except (OSError, ValueError, pd.errors.ParserError) as error:
                    trace_status = "unreadable"
                    issues.append(str(error))

        audit_rows.append({
            "review_id": review_id,
            "potassium_mM": run["potassium_mM"],
            "concentration_nM": run["concentration_nM"],
            "mode": run["mode"],
            "apd90_ms": run["apd90_ms"],
            "final_beat_apd90_ms": run.get("final_beat_apd90_ms", np.nan),
            "summary_status": summary_status,
            "reported_outcome": reported_outcome,
            "steady_state_converged": run["steady_state_converged"],
            "capture_failure": run["capture_failure"],
            "repolarization_failure": run["repolarization_failure"],
            "capture_failures_last10": run["capture_failures_last10"],
            "repolarization_failures_last10": run["repolarization_failures_last10"],
            "trace_file": trace_name,
            "trace_status": trace_status,
            "blind_plot": trace_plot,
            "trace_review_status": "not_reviewed",
            "apd_detector_validation": "not_verified",
            "issues": "; ".join(issues),
        })

    outcome_audit = pd.DataFrame(audit_rows)
    outcome_audit.to_csv("data/processed/nilotinib_week8_outcome_audit_v1.csv", index=False)
    print(outcome_audit[["review_id", "mode", "concentration_nM", "summary_status", "trace_status", "issues"]].to_string(index=False))
    print("all BCL 1000 ms rows, including unconverged runs, are retained in the outcome audit")
    print("blind plot IDs are stable only while the input rows and their order stay the same")
    print("review anonymous plots before opening the outcome audit, which reveals their conditions")
    print("summary checks do not verify APD detection or voltage-trace classifications")

    # WEEK 9

    potassium_results = results[(results["bcl_ms"] == 1000) & results["potassium_mM"].isin([5.4, 3.0])].copy()
    if potassium_results.duplicated(["potassium_mM", "concentration_nM", "mode"]).any():
        raise ValueError("Duplicate potassium, dose, and mode in Week 9")

    potassium_conditions = [(0, "control")]
    for mode in modes:
        for dose in doses[1:]:
            potassium_conditions.append((dose, mode))

    for _, run in potassium_results.iterrows():
        if (run["concentration_nM"], run["mode"]) not in potassium_conditions:
            raise ValueError("Unexpected dose or mode in the potassium comparison")

    potassium_rows = []
    for dose, mode in potassium_conditions:
        row = {
            "concentration_nM": dose,
            "free_cmax_multiple": dose / FREE_CMAX,
            "mode": mode,
            "above_free_cmax": dose > FREE_CMAX,
            "normal_apd90_ms": np.nan,
            "low_apd90_ms": np.nan,
            "normal_status": "missing",
            "low_status": "missing",
            "low_minus_normal_ms": np.nan,
            "reported_settings_check": "not_verified",
            "comparison_status": "unavailable",
        }

        paired_runs = []
        for potassium, label in zip([5.4, 3.0], ["normal", "low"]):
            condition = potassium_results[(potassium_results["potassium_mM"] == potassium)
                                         & (potassium_results["concentration_nM"] == dose)
                                         & (potassium_results["mode"] == mode)]
            if len(condition) == 0:
                paired_runs.append(None)
                continue

            run = condition.iloc[0]
            paired_runs.append(run)
            for column in ["steady_state_converged", "capture_failure", "repolarization_failure"]:
                if pd.isna(run[column]) or run[column] not in [True, False]:
                    raise ValueError(f"Invalid {column} at {potassium} mM, {dose} nM, {mode}")

            status = "success"
            if not run["steady_state_converged"]:
                status = "unconverged"
            elif run["capture_failure"] or run["repolarization_failure"]:
                status = "final_beat_failure"
            elif run["capture_failures_last10"] > 0 or run["repolarization_failures_last10"] > 0:
                status = "recent_failures"

            for column in ["capture_failures_last10", "repolarization_failures_last10"]:
                value = run[column]
                if not np.isfinite(value) or value < 0 or value > 10 or value != int(value):
                    raise ValueError(f"Invalid {column} at {potassium} mM, {dose} nM, {mode}")

            if status == "success":
                for column in ["apd90_ms", "beats_simulated", "apd90_range_last10_ms", "peak_calcium_range_last10_pct"]:
                    if not np.isfinite(run[column]):
                        status = "invalid_summary"
                if status == "success":
                    if run["apd90_ms"] <= 0 or run["beats_simulated"] < 900:
                        status = "invalid_summary"
                    elif not (0 <= run["apd90_range_last10_ms"] < 0.1):
                        status = "not_stable"
                    elif not (0 <= run["peak_calcium_range_last10_pct"] < 0.1):
                        status = "not_stable"

            row[f"{label}_status"] = status
            if status == "success":
                row[f"{label}_apd90_ms"] = run["apd90_ms"]

        normal_run, low_run = paired_runs
        if normal_run is not None and low_run is not None:
            settings_status = "match"
            if "cell_type" not in potassium_results.columns:
                settings_status = "not_verified"
            elif pd.isna(normal_run["cell_type"]) or pd.isna(low_run["cell_type"]):
                settings_status = "not_verified"
            elif normal_run["cell_type"] != low_run["cell_type"]:
                settings_status = "mismatch"

            for current in current_map.values():
                column = f"{current}_scaled_parameter"
                if column not in potassium_results.columns:
                    if settings_status != "mismatch":
                        settings_status = "not_verified"
                elif not np.isfinite(normal_run[column]) or not np.isfinite(low_run[column]):
                    if settings_status != "mismatch":
                        settings_status = "not_verified"
                elif not np.isclose(normal_run[column], low_run[column], rtol=1e-9, atol=1e-12):
                    settings_status = "mismatch"

            row["reported_settings_check"] = settings_status
            if row["normal_status"] == "success" and row["low_status"] == "success":
                if settings_status == "mismatch":
                    row["comparison_status"] = "settings_mismatch"
                else:
                    row["low_minus_normal_ms"] = row["low_apd90_ms"] - row["normal_apd90_ms"]
                    row["comparison_status"] = "available"

        potassium_rows.append(row)

    potassium_comparison = pd.DataFrame(potassium_rows)
    potassium_comparison.to_csv("data/processed/nilotinib_week9_potassium_comparison_v1.csv", index=False)
    print(potassium_comparison.to_string(index=False))
    print("positive low minus normal means longer APD90 at 3.0 mM potassium")
    print("above_free_cmax flags exposures above the 60.4 nM free-Cmax reference")
    print("this potassium comparison is mechanistic sensitivity; it does not predict an individual patient's response")
    print("matching reported settings does not independently verify model files or initialization")

    available_pairs = potassium_comparison[potassium_comparison["comparison_status"] == "available"]
    plot_file = Path("data/processed/nilotinib_week9_potassium_comparison_v1.png")
    if len(available_pairs) == 0:
        if plot_file.exists():
            plot_file.unlink()
        print("no usable potassium pairs; the comparison table records missing or unusable conditions")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for i, mode in enumerate(modes):
            data = potassium_comparison[potassium_comparison["mode"] == mode]
            anchor = data[data["concentration_nM"] == 0.5 * FREE_CMAX]
            unavailable = data[data["comparison_status"] != "available"]

            axes[i].plot(data["free_cmax_multiple"], data["low_minus_normal_ms"],
                         color="tab:blue", marker="o", label="3.0 minus 5.4 mM potassium")
            axes[i].scatter(anchor["free_cmax_multiple"], anchor["low_minus_normal_ms"],
                            color="tab:orange", marker="D", label="30.2 nM (below assay range)")
            axes[i].axhline(0, color="gray", linestyle="--")

            control_pair = potassium_comparison[potassium_comparison["mode"] == "control"].iloc[0]
            if control_pair["comparison_status"] == "available":
                axes[i].axhline(control_pair["low_minus_normal_ms"], color="tab:green",
                                linestyle=":", label="Drug-free potassium difference")
            if len(unavailable) > 0:
                axes[i].scatter(unavailable["free_cmax_multiple"], [0.03] * len(unavailable),
                                transform=axes[i].get_xaxis_transform(), color="red",
                                marker="x", label="Comparison unavailable")

            axes[i].set_xscale("log")
            axes[i].set_xlim(0.4, 120)
            axes[i].set_title(mode.replace("_", " "))
            axes[i].set_xlabel("Nilotinib concentration / free Cmax")
            axes[i].legend(fontsize=8)

        axes[0].set_ylabel("APD90 at 3.0 mM - APD90 at 5.4 mM (ms)")
        fig.suptitle("Potassium sensitivity at BCL 1000 ms")
        fig.text(0.5, 0.01, "x > 1 exceeds free Cmax. Crosses flag unavailable values and have no APD90 magnitude.",
                 ha="center", fontsize=9)
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        fig.savefig(plot_file, dpi=200)
        plt.show()

# WEEK 10

bootstrap_seed = 10
rng = np.random.default_rng(bootstrap_seed)
target_samples = 200
max_attempts = 1000

strata = []
for channel in current_map:
    channel_data = nilotinib[nilotinib["channel"] == channel]
    for dose in sorted(channel_data["Conc"].unique()):
        group = channel_data[channel_data["Conc"] == dose]
        if not np.isfinite(group["block"]).all() or not np.isfinite(dose) or dose <= 0:
            raise ValueError(f"Invalid bootstrap input for {channel} at {dose} nM")
        if not (group["Units"] == "nM").all():
            raise ValueError("Bootstrap concentrations must be in nM")
        strata.append((channel, dose, group["block"].to_numpy() / 100))

def fit_bootstrap_ic50(c, b, initial_ic50):
    fitted_um = curve_fit(hill_model, c / 1000, b, p0=[initial_ic50 / 1000],
                          bounds=(0, float("inf")), maxfev=10000,
                          gtol=1e-14, ftol=1e-12, xtol=1e-12, x_scale="jac")[0][0]
    return fitted_um * 1000

bootstrap_reference = {}
for channel in current_map:
    channel_data = nilotinib[nilotinib["channel"] == channel]
    c = channel_data["Conc"].to_numpy()
    b = channel_data["block"].to_numpy() / 100
    bootstrap_reference[channel] = fit_bootstrap_ic50(c, b, ic50_results[channel]["IC50"])

sample_rows = []
attempt_rows = []
successful_samples = 0
attempt = 0

while successful_samples < target_samples and attempt < max_attempts:
    attempt += 1
    draw_rows = []
    complete_sample = True

    for channel, current in current_map.items():
        sampled_concentrations = []
        sampled_blocks = []
        for stratum_channel, dose, blocks in strata:
            if stratum_channel == channel:
                resampled = rng.choice(blocks, size=len(blocks), replace=True)
                sampled_concentrations.extend([dose] * len(blocks))
                sampled_blocks.extend(resampled)

        c = np.array(sampled_concentrations)
        b = np.array(sampled_blocks)
        fitted_ic50 = np.nan
        fit_status = "success"
        error_message = ""

        if np.all(b == 0):
            fitted_ic50 = np.inf
            fit_status = "unbounded_ic50"
            error_message = "All resampled blocks are zero; no finite IC50 is identified"
            complete_sample = False
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", OptimizeWarning)
                    fitted_ic50 = fit_bootstrap_ic50(c, b, bootstrap_reference[channel])
                if not np.isfinite(fitted_ic50) or fitted_ic50 <= 0:
                    raise ValueError("Fitted IC50 is not finite and positive")
                predicted = hill_model(np.array(doses), fitted_ic50)
                if not np.isfinite(predicted).all() or not ((predicted >= 0) & (predicted <= 1)).all():
                    raise ValueError("Invalid bootstrap block predictions")
                if (np.diff(predicted) < 0).any():
                    raise ValueError("Bootstrap block predictions are not monotonic")
            except (RuntimeError, ValueError, FloatingPointError, OptimizeWarning) as error:
                fitted_ic50 = np.nan
                fit_status = "fit_failed"
                error_message = str(error)
                complete_sample = False

        draw_rows.append({
            "attempt": attempt,
            "sample_id": np.nan,
            "seed": bootstrap_seed,
            "channel": channel,
            "current": current,
            "ic50_nm": fitted_ic50,
            "h": 1,
            "fit_flag": ic50_results[channel]["Fit Flag"],
            "fit_status": fit_status,
            "error": error_message,
        })

    if complete_sample:
        successful_samples += 1
        for row in draw_rows:
            row["sample_id"] = successful_samples
            sample_rows.append(row.copy())
    attempt_rows.extend(draw_rows)

bootstrap_attempts = pd.DataFrame(attempt_rows)
bootstrap_samples = pd.DataFrame(sample_rows, columns=bootstrap_attempts.columns)
bootstrap_attempts.to_csv("data/processed/nilotinib_week10_bootstrap_attempts_v1.csv", index=False)
bootstrap_samples.to_csv("data/processed/nilotinib_week10_parameter_samples_v1.csv", index=False)

interval_rows = []
for channel, current in current_map.items():
    channel_attempts = bootstrap_attempts[bootstrap_attempts["channel"] == channel]
    usable = channel_attempts[channel_attempts["fit_status"] != "fit_failed"]
    if len(usable) == 0:
        raise ValueError(f"No usable bootstrap draws for {channel}; see the attempt log")
    values = usable["ic50_nm"].to_numpy()
    lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975], method="inverted_cdf")

    interval_rows.append({
        "channel": channel,
        "current": current,
        "metric": "ic50_nm",
        "point_estimate": bootstrap_reference[channel],
        "week4_ic50_nm": ic50_results[channel]["IC50"],
        "concentration_nm": np.nan,
        "lower_2_5": lower,
        "median": median,
        "upper_97_5": upper,
        "usable_draws": len(usable),
        "unbounded_draws": (channel_attempts["fit_status"] == "unbounded_ic50").sum(),
        "failed_fits": (channel_attempts["fit_status"] == "fit_failed").sum(),
        "fit_flag": ic50_results[channel]["Fit Flag"],
    })

    for dose in doses:
        blocks = hill_model(dose, values)
        lower, median, upper = np.quantile(blocks, [0.025, 0.5, 0.975], method="inverted_cdf")
        interval_rows.append({
            "channel": channel,
            "current": current,
            "metric": "block_fraction",
            "point_estimate": hill_model(dose, bootstrap_reference[channel]),
            "week4_ic50_nm": ic50_results[channel]["IC50"],
            "concentration_nm": dose,
            "lower_2_5": lower,
            "median": median,
            "upper_97_5": upper,
            "usable_draws": len(usable),
            "unbounded_draws": (channel_attempts["fit_status"] == "unbounded_ic50").sum(),
            "failed_fits": (channel_attempts["fit_status"] == "fit_failed").sum(),
            "fit_flag": ic50_results[channel]["Fit Flag"],
        })

bootstrap_intervals = pd.DataFrame(interval_rows)
bootstrap_intervals.to_csv("data/processed/nilotinib_week10_intervals_v1.csv", index=False)

bootstrap_prediction_rows = []
for _, parameter in bootstrap_samples.iterrows():
    for dose in doses:
        block = hill_model(dose, parameter["ic50_nm"])
        bootstrap_prediction_rows.append({
            "sample_id": parameter["sample_id"],
            "attempt": parameter["attempt"],
            "current": parameter["current"],
            "concentration_nm": dose,
            "block_fraction": block,
            "remaining_fraction": 1 - block,
        })

bootstrap_predictions = pd.DataFrame(bootstrap_prediction_rows,
                                     columns=["sample_id", "attempt", "current", "concentration_nm",
                                              "block_fraction", "remaining_fraction"])
bootstrap_predictions.to_csv("data/processed/nilotinib_week10_block_samples_v1.csv", index=False)

print(f"Week 10: {successful_samples} complete finite parameter sets from {attempt} bootstrap attempts")
print(bootstrap_attempts.groupby(["channel", "fit_status"]).size().to_string())
print(bootstrap_intervals[bootstrap_intervals["metric"] == "ic50_nm"].to_string(index=False))
print("Week 10 fits use micromolar internally and export IC50 in nM for numerical stability")
print("point_estimate uses the refit; week4_ic50_nm records the earlier estimate for comparison")
print("intervals use all usable channel draws, including unbounded IC50 draws recorded as inf")
print("the finite parameter sets exclude incomplete draws; they underrepresent any unbounded uncertainty tail")
print("bootstrap percentiles describe experimental resampling and fitted-parameter uncertainty, not patient variability")
print("APD90 uncertainty still requires simulations using the exported parameter sets")

if successful_samples < target_samples:
    raise ValueError(f"Only {successful_samples} complete samples after {max_attempts} attempts; inspect the bootstrap log")

# WEEK 11

primary_file = Path("data/processed/week5_6_dose_response.csv")
base_file = Path("data/processed/week11_base_ord_results.csv")

if not primary_file.is_file():
    print("Week 11 needs the primary simulation results before drafting the cellular findings")
else:
    primary = pd.read_csv("data/processed/nilotinib_week6_checked_v1.csv")
    primary["model"] = "CiPAORdv1.0"
    base = pd.DataFrame(columns=primary.columns)

    if base_file.is_file():
        base = pd.read_csv(base_file)
        base_required = ["concentration_nM", "potassium_mM", "bcl_ms", "mode", "cell_type",
                         "apd90_ms", "steady_state_converged", "capture_failure",
                         "repolarization_failure", "capture_failures_last10",
                         "repolarization_failures_last10", "beats_simulated",
                         "apd90_range_last10_ms", "peak_calcium_range_last10_pct"]
        for column in base_required:
            if column not in base.columns:
                raise ValueError(f"Missing base ORd column: {column}")
        for column in ["concentration_nM", "potassium_mM", "bcl_ms", "apd90_ms",
                       "capture_failures_last10", "repolarization_failures_last10",
                       "beats_simulated", "apd90_range_last10_ms", "peak_calcium_range_last10_pct"]:
            base[column] = pd.to_numeric(base[column], errors="raise")
        for column in ["concentration_nM", "potassium_mM", "bcl_ms"]:
            if not np.isfinite(base[column]).all():
                raise ValueError(f"Missing or invalid base ORd {column}")
        for column in ["steady_state_converged", "capture_failure", "repolarization_failure"]:
            if not base[column].isin([True, False]).all():
                raise ValueError(f"Missing or invalid base ORd {column}")

        base = base[(base["potassium_mM"] == 5.4) & (base["bcl_ms"] == 1000)
                    & base["concentration_nM"].isin([0, 0.5 * FREE_CMAX, 6000])].copy()
        if not (base["cell_type"] == "endocardial").all():
            raise ValueError("Week 11 base ORd comparison requires endocardial cells")
        if base.duplicated(["concentration_nM", "mode"]).any():
            raise ValueError("Duplicate base ORd dose and mode")

        base["model"] = "base_ORd"
        base["analysis_apd90_ms"] = np.nan
        for row in base.index:
            run = base.loc[row]
            valid = True
            for column in ["apd90_ms", "beats_simulated", "apd90_range_last10_ms",
                           "peak_calcium_range_last10_pct", "capture_failures_last10",
                           "repolarization_failures_last10"]:
                if not np.isfinite(run[column]):
                    valid = False
            if not run["steady_state_converged"] or run["capture_failure"] or run["repolarization_failure"]:
                valid = False
            if run["capture_failures_last10"] != 0 or run["repolarization_failures_last10"] != 0:
                valid = False
            if run["apd90_ms"] <= 0 or run["beats_simulated"] < 900:
                valid = False
            if not (0 <= run["apd90_range_last10_ms"] < 0.1):
                valid = False
            if not (0 <= run["peak_calcium_range_last10_pct"] < 0.1):
                valid = False
            if valid:
                base.loc[row, "analysis_apd90_ms"] = run["apd90_ms"]

        allowed_base_conditions = [(0, "control"), (0.5 * FREE_CMAX, "herg_only"),
                                   (0.5 * FREE_CMAX, "multichannel"), (6000, "herg_only"),
                                   (6000, "multichannel")]
        for _, run in base.iterrows():
            if (run["concentration_nM"], run["mode"]) not in allowed_base_conditions:
                raise ValueError("Unexpected base ORd control or drug mode")

    model_rows = []
    for dose in [0.5 * FREE_CMAX, 6000]:
        row = {"concentration_nM": dose, "free_cmax_multiple": dose / FREE_CMAX,
               "primary_control_apd90_ms": np.nan, "base_control_apd90_ms": np.nan,
               "primary_herg_apd90_ms": np.nan, "primary_multichannel_apd90_ms": np.nan,
               "base_herg_apd90_ms": np.nan, "base_multichannel_apd90_ms": np.nan,
               "primary_multichannel_minus_herg_ms": np.nan,
               "base_multichannel_minus_herg_ms": np.nan,
               "direction_comparison": "unavailable"}
        for label, table in [("primary", primary), ("base", base)]:
            control_rows = table[(table["concentration_nM"] == 0) & (table["mode"] == "control")]
            if len(control_rows) == 1:
                row[f"{label}_control_apd90_ms"] = control_rows.iloc[0]["analysis_apd90_ms"]
            for mode, short_mode in [("herg_only", "herg"), ("multichannel", "multichannel")]:
                condition = table[(table["concentration_nM"] == dose) & (table["mode"] == mode)]
                if len(condition) == 1:
                    row[f"{label}_{short_mode}_apd90_ms"] = condition.iloc[0]["analysis_apd90_ms"]
            if np.isfinite(row[f"{label}_control_apd90_ms"]):
                row[f"{label}_multichannel_minus_herg_ms"] = (
                    row[f"{label}_multichannel_apd90_ms"] - row[f"{label}_herg_apd90_ms"])

        primary_effect = row["primary_multichannel_minus_herg_ms"]
        base_effect = row["base_multichannel_minus_herg_ms"]
        if np.isfinite(primary_effect) and np.isfinite(base_effect):
            if primary_effect == 0 and base_effect == 0:
                row["direction_comparison"] = "both_zero"
            elif np.sign(primary_effect) == np.sign(base_effect):
                row["direction_comparison"] = "same_direction"
            else:
                row["direction_comparison"] = "different_direction_or_zero"
        model_rows.append(row)

    model_comparison = pd.DataFrame(model_rows)
    model_comparison.to_csv("data/processed/nilotinib_week11_model_comparison_v1.csv", index=False)

    model_plot_file = Path("data/processed/nilotinib_week11_model_comparison_v1.png")
    paired_effects = model_comparison[["primary_multichannel_minus_herg_ms", "base_multichannel_minus_herg_ms"]]
    if paired_effects.notna().all(axis=1).any():
        fig, ax = plt.subplots(figsize=(8, 5))
        for column, label in [("primary_multichannel_minus_herg_ms", "CiPAORdv1.0"),
                              ("base_multichannel_minus_herg_ms", "base ORd")]:
            ax.plot(model_comparison["free_cmax_multiple"], model_comparison[column],
                    marker="o", label=label)
        ax.axhline(0, color="gray", linestyle="--")
        unavailable = model_comparison[model_comparison["direction_comparison"] == "unavailable"]
        if len(unavailable) > 0:
            ax.scatter(unavailable["free_cmax_multiple"], [0.03] * len(unavailable),
                       transform=ax.get_xaxis_transform(), color="red", marker="x",
                       label="Comparison unavailable (marker only)")
        ax.set_xscale("log")
        ax.set_xlim(0.4, 120)
        ax.set_xlabel("Nilotinib concentration / free Cmax")
        ax.set_ylabel("Multichannel - hERG-only APD90 (ms)")
        ax.set_title("Model comparison at potassium 5.4 mM, BCL 1000 ms")
        ax.legend()
        fig.tight_layout()
        fig.savefig(model_plot_file, dpi=200)
        plt.show()
    elif model_plot_file.exists():
        model_plot_file.unlink()

    event_rows = []
    for table in [primary, base]:
        for _, run in table.iterrows():
            trace_name = run.get("trace_file", "")
            trace_available = False
            if pd.notna(trace_name) and str(trace_name).strip():
                trace_path = Path(str(trace_name))
                for candidate in [trace_path, Path("data/processed") / trace_path,
                                  Path("data/processed/traces") / trace_path,
                                  Path("data/raw") / trace_path, Path("data/traces") / trace_path]:
                    if candidate.is_file():
                        trace_available = True
                        break
            event_rows.append({
                "model": run["model"],
                "concentration_nM": run["concentration_nM"],
                "mode": run["mode"],
                "reported_ead_status": run.get("ead_status", "not_supplied"),
                "reported_outcome": run.get("outcome", "not_supplied"),
                "trace_file": trace_name,
                "trace_available": trace_available,
                "ead_rule_status": "not_verified",
                "visual_event_audit": "not_verified",
            })

    event_audit = pd.DataFrame(event_rows)
    event_audit.to_csv("data/processed/nilotinib_week11_event_audit_v1.csv", index=False)

    mode_comparison = pd.read_csv("data/processed/nilotinib_week7_comparison_v1.csv")
    potassium_table = pd.read_csv("data/processed/nilotinib_week9_potassium_comparison_v1.csv")
    draft = [
        "WEEK 11 RESULTS AND LIMITATIONS DRAFT",
        "",
        "Results",
        f"The source dataset contains {len(nilotinib)} nilotinib observations across seven assay channels.",
        "Primary cellular results use endocardial CiPAORdv1.0, potassium 5.4 mM, and BCL 1000 ms.",
        "Primary APD90 summaries and model identity are taken from the supplied results; model-file identity is not independently verified.",
        "",
        "Primary mode comparison",
        mode_comparison[["concentration_nM", "free_cmax_multiple", "herg_apd90_ms",
                         "multichannel_apd90_ms", "multichannel_minus_herg_ms",
                         "comparison_status"]].to_string(index=False),
        "",
        "A negative multichannel-minus-hERG value means shorter APD90 with multichannel block at the matched dose.",
        "The combined difference is consistent with contributions from non-hERG currents, but it does not isolate individual current effects.",
        "The 30.2 nM dose is below the measured assay range. The 6000 nM dose is approximately 99.34 times free Cmax.",
        "",
        "Base ORd robustness",
        model_comparison.to_string(index=False),
        "Direction comparisons use the exact signs of available effects. They do not establish statistical significance or equivalence.",
        "",
        "Limitations",
        f"{primary['analysis_apd90_ms'].isna().sum()} primary condition(s) lack a usable converged APD90.",
        f"{len(base)} base ORd subset rows are available; the planned subset has five unique conditions.",
        f"{potassium_table['low_apd90_ms'].notna().sum()} low-potassium APD90 values are available for the 11 planned pairs.",
        f"{event_audit['trace_available'].sum()} of {len(event_audit)} listed event traces were found.",
        "The frozen EAD rule and visual event classifications are not verified. No absence-of-EAD conclusion is supported.",
        "APD90 and cellular outcomes cannot be converted directly into patient QT changes or individual risk.",
        "Many non-hERG IC50 estimates are extrapolated beyond the measured concentration range.",
        "Week 10 refitted point estimates use improved numerical scaling; the earlier nominal simulations used the Week 5 parameter export.",
        "The finite bootstrap parameter sets exclude unbounded IK1 draws; the interval table retains that uncertainty tail.",
        "APD90 uncertainty propagation and independent model/initialization checks remain unverified.",
    ]
    if not base_file.is_file():
        draft.append("The base ORd results file is missing, so model robustness cannot yet be assessed.")
    draft_path = Path("data/processed/nilotinib_week11_results_v1.txt")
    draft_path.write_text("\n".join(draft) + "\n")

    freeze_files = [Path("main.py"), Path("requirements.txt"),
                    Path("data/raw/mergedpatchclampdata-20160514.csv"), primary_file,
                    Path("data/processed/nilotinib_parameters_v1.csv"),
                    Path("data/processed/nilotinib_week6_checked_v1.csv"),
                    Path("data/processed/nilotinib_week7_comparison_v1.csv"),
                    Path("data/processed/nilotinib_week10_intervals_v1.csv"),
                    Path("data/processed/nilotinib_week11_model_comparison_v1.csv"),
                    Path("data/processed/nilotinib_week11_event_audit_v1.csv"), draft_path]
    if base_file.is_file():
        freeze_files.append(base_file)
    if model_plot_file.is_file():
        freeze_files.append(model_plot_file)

    manifest_rows = []
    for source in freeze_files:
        manifest_rows.append({"source_file": str(source),
                              "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    manifest = pd.DataFrame(manifest_rows)
    snapshot_id = hashlib.sha256(manifest.to_csv(index=False).encode()).hexdigest()[:12]
    snapshot = Path("data/processed") / f"nilotinib_week11_snapshot_{snapshot_id}"
    snapshot.mkdir(exist_ok=True)

    for source in freeze_files:
        destination = snapshot / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != source.read_bytes():
                raise ValueError(f"Snapshot content changed: {destination}")
        else:
            shutil.copy2(source, destination)
    manifest.to_csv(snapshot / "manifest.csv", index=False)

    print(model_comparison.to_string(index=False))
    print(f"Week 11 tables and draft are frozen in {snapshot}")
    print("EAD rule, visual event review, and full model validation remain unverified")
