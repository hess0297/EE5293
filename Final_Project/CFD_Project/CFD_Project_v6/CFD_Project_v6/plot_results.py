"""
File:     plot_results.py
Author:   Tim Hess
Class:    EE 5239 - Final Project
Date:     12/21/2026

Purpose:  Makes simple plots from the CSV files in the results folder:
              - RMS versus iteration for the first time step
              - speed and pressure of the final flow
              - inlet speed versus time
              - inlet and outlet flow versus time (the step or ramp response)
          Run it from the project folder:
              pip install numpy pandas matplotlib
              python plot_results.py
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results_folder = "results"
plot_folder = os.path.join(results_folder, "plots")
if not os.path.exists(plot_folder):
    os.makedirs(plot_folder)


def short_name(filename):
    """results/flow_airfoil.csv becomes flow_airfoil"""
    name = os.path.basename(filename)
    name = name.replace(".csv", "")
    return name


# 1. RMS versus iteration for the first time step.
for filename in glob.glob(os.path.join(results_folder, "convergence_*.csv")):
    data = pd.read_csv(filename)
    data = data[data["step"] == 1]
    if len(data) == 0:
        continue

    name = short_name(filename)
    plt.figure()
    plt.plot(data["iteration"], data["rms"], marker="o")
    plt.xlabel("Optimization iteration")
    plt.ylabel("Navier-Stokes residual RMS")
    plt.title(name.replace("convergence_", ""))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, name + ".png"))
    plt.close()

# 2. Speed and pressure of the final flow.
for filename in glob.glob(os.path.join(results_folder, "flow_*.csv")):
    data = pd.read_csv(filename)
    nx = data["x"].nunique()
    ny = data["y"].nunique()
    u = data["u"].to_numpy().reshape(ny, nx)
    v = data["v"].to_numpy().reshape(ny, nx)
    p = data["pressure"].to_numpy().reshape(ny, nx)
    cell = data["cell"].to_numpy().reshape(ny, nx)
    wall = (cell == 1)
    speed = np.sqrt(u * u + v * v)
    name = short_name(filename)

    plt.figure(figsize=(9, 4))
    plt.imshow(np.ma.masked_where(wall, speed), origin="lower")
    plt.colorbar(label="speed (m/s)")
    plt.xlabel("Grid column")
    plt.ylabel("Grid row")
    plt.title(name + " speed")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, name + "_speed.png"))
    plt.close()

    plt.figure(figsize=(9, 4))
    plt.imshow(np.ma.masked_where(wall, p), origin="lower")
    plt.colorbar(label="pressure (Pa)")
    plt.xlabel("Grid column")
    plt.ylabel("Grid row")
    plt.title(name + " pressure")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, name + "_pressure.png"))
    plt.close()

# 3. Inlet speed versus time.
for filename in glob.glob(os.path.join(results_folder, "speed_*.csv")):
    data = pd.read_csv(filename)
    if len(data) == 0:
        continue

    name = short_name(filename)
    plt.figure()
    plt.plot(data["time_s"], data["speed_m_s"])
    plt.xlabel("Simulation time (seconds)")
    plt.ylabel("Inlet speed (m/s)")
    plt.title(name.replace("speed_", ""))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, name + ".png"))
    plt.close()

# 4. Inlet and outlet flow versus time (the response to the step or ramp).
for filename in glob.glob(os.path.join(results_folder, "speed_*.csv")):
    data = pd.read_csv(filename)

    # Files from older versions do not have the flow columns.
    if len(data) == 0 or "outlet_flow" not in data.columns:
        continue

    name = short_name(filename).replace("speed_", "")
    plt.figure()
    plt.plot(data["time_s"], data["inlet_flow"], label="inlet")
    plt.plot(data["time_s"], data["outlet_flow"], label="outlet")
    plt.xlabel("Simulation time (seconds)")
    plt.ylabel("Flow rate (m^2/s)")
    plt.title(name)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_folder, "response_" + name + ".png"))
    plt.close()

print("Saved plots in " + plot_folder)
