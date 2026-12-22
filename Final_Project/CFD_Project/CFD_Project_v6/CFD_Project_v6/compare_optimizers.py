"""
File:     compare_optimizers.py
Author:   Tim Hess
Class:    EE 5239 - Final Project
Date:     12/22/2026

Purpose:  Compares the three nonlinear optimization methods, using the CSV
          files in the results folder. It makes:
              - RMS versus iteration for one time step
              - RMS versus time for the same time step
              - results/comparison.csv, a table with one row per simulation
          The time step is the first one where the inlet speed changes. That
          is the hardest one, and the methods start it from nearly the same
          flow.
          Run it from the project folder:
              pip install pandas matplotlib
              python compare_optimizers.py
"""

import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

results_folder = "results"
plot_folder = os.path.join(results_folder, "plots")
if not os.path.exists(plot_folder):
    os.makedirs(plot_folder)

methods = ["coordinate_descent", "gradient_descent",
           "nonlinear_conjugate_gradient"]
labels = ["coordinate descent", "gradient descent", "conjugate gradient"]
colors = ["#257de0", "#f47230", "#00b894"]
styles = ["-", "--", "-."]


def save_plot(curves, column, x_label, title, filename):
    """Draws the RMS of each method on a log scale and saves the picture."""
    plt.figure(figsize=(8, 4.5))
    for k in range(len(methods)):
        if methods[k] in curves:
            data = curves[methods[k]]
            plt.plot(data[column], data["rms"], color=colors[k],
                     linestyle=styles[k], linewidth=2, label=labels[k])
    plt.yscale("log")
    plt.xlabel(x_label)
    plt.ylabel("Navier-Stokes residual RMS")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, filename), dpi=130)
    plt.close()


table = []
for geometry in ["water_pipe", "airfoil"]:
    for test in ["step", "ramp"]:
        case = geometry + "_" + test

        # Find every learning rate, using the names of the files.
        rates = []
        for filename in sorted(glob.glob(os.path.join(
                results_folder, "history_" + case + "_*.csv"))):
            rate = filename.replace(".csv", "").split("_lr_")[1]
            if rate not in rates:
                rates.append(rate)

        for rate in rates:
            curves = {}
            rows = []
            for method in methods:
                name = case + "_" + method + "_lr_" + rate + ".csv"
                history_file = os.path.join(results_folder, "history_" + name)
                rms_file = os.path.join(results_folder, "convergence_" + name)
                speed_file = os.path.join(results_folder, "speed_" + name)
                if not os.path.exists(history_file):
                    continue

                history = pd.read_csv(history_file)
                if "stop_reason" not in history.columns:
                    print("Skipped a file from an older version: " + name)
                    continue

                # The first time step where the inlet speed changes.
                speed = pd.read_csv(speed_file)
                is_changed = speed["speed_m_s"] > speed["speed_m_s"].iloc[0]
                step = speed[is_changed]["step"].iloc[0]

                curve = pd.read_csv(rms_file)
                curve = curve[curve["step"] == step].copy()
                curve["milliseconds"] = curve["seconds"] * 1000
                curves[method] = curve

                iterations = history["iterations"].sum()
                seconds = history["optimizer_seconds"].sum()
                row = {"case": case, "method": method,
                       "learning_rate": float(rate),
                       "iterations": iterations,
                       "optimizer_seconds": seconds,
                       "ms_per_iteration": 1000 * seconds / iterations,
                       "average_rms": history["final_rms"].mean()}
                for reason in ["tolerance", "stalled", "no_step", "limit"]:
                    is_reason = history["stop_reason"] == reason
                    row["percent_" + reason] = 100 * is_reason.mean()
                rows.append(row)

            if len(curves) == 0:
                continue

            # The target is the worst final RMS, so every method reaches it.
            target = 0
            for method in curves:
                target = max(target, curves[method]["rms"].iloc[-1])

            for row in rows:
                curve = curves[row["method"]]
                reached = curve[curve["rms"] <= target].iloc[0]
                row["target_rms"] = target
                row["iterations_to_target"] = int(reached["iteration"])
                row["ms_to_target"] = reached["milliseconds"]
                table.append(row)

            title = case + ", time step " + str(step) \
                + " (learning rate " + str(float(rate)) + ")"
            save_plot(curves, "iteration", "Optimizer iteration", title,
                      "compare_iterations_" + case + "_lr_" + rate + ".png")
            save_plot(curves, "milliseconds", "Optimizer time (ms)", title,
                      "compare_time_" + case + "_lr_" + rate + ".png")

if len(table) == 0:
    print("No results found. Run the simulations first.")
else:
    table = pd.DataFrame(table)
    table.to_csv(os.path.join(results_folder, "comparison.csv"), index=False)
    print(table[["case", "method", "learning_rate", "iterations",
                 "optimizer_seconds", "average_rms", "percent_tolerance",
                 "iterations_to_target", "ms_to_target"]].to_string(
                     index=False, float_format=lambda x: "%.3g" % x))
    print("Saved results/comparison.csv and the plots in " + plot_folder)
