"""
File:     visualize_flows.py
Author:   Tim Hess
Class:    EE 5239 - Final Project
Date:     12/21/2026

Purpose:  Shows the final flow of every simulation.
          Run it from the project folder after the C++ program finishes:
              pip install numpy pandas matplotlib
              python visualize_flows.py

          For every results/flow_*.csv it saves a picture in
          results/plots with:
              - speed and streamlines
              - pressure
              - the velocity across each inlet and outlet
              - the flow rate in and out of each opening
          It also prints a check: does water leave through every outlet,
          and is the flow in equal to the flow out?
"""

import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Cell type numbers (the same as cfdData.h)
FLUID = 0
WALL = 1
INLET = 2
OUTLET = 3
FARFIELD = 4

# A difference between flow in and flow out below 5% counts as a pass.
FLUX_TOLERANCE = 0.05

# Set to True to open every picture in a window.
SHOW_PICTURES = False


def read_flow(filename):
    """Reads one flow file. Returns nx, ny, dx and the 2D arrays.
    Row j of each array is one row of cells (j = 0 is the bottom)."""
    data = pd.read_csv(filename)
    nx = data["x"].nunique()
    ny = data["y"].nunique()
    dx = data["x"][1] - data["x"][0]

    # output.cpp writes one row (j) at a time, i going across.
    u = data["u"].to_numpy().reshape(ny, nx)
    v = data["v"].to_numpy().reshape(ny, nx)
    p = data["pressure"].to_numpy().reshape(ny, nx)
    cell = data["cell"].to_numpy().reshape(ny, nx)
    return nx, ny, dx, u, v, p, cell


def find_side(cell, i, j, nx, ny):
    """Which side of the pipe an inlet or outlet cell is on.
    The fluid is on the other side: fluid to the left means the cell
    is on the right side. Returns "", if no fluid is next to it."""
    side = ""
    if i > 0 and cell[j, i - 1] == FLUID:
        side = "right"
    elif i < nx - 1 and cell[j, i + 1] == FLUID:
        side = "left"
    elif j > 0 and cell[j - 1, i] == FLUID:
        side = "top"
    elif j < ny - 1 and cell[j + 1, i] == FLUID:
        side = "bottom"
    return side


def outward_speed(u, v, i, j, side):
    """The velocity going OUT of the pipe through this cell."""
    speed = 0.0
    if side == "right":
        speed = u[j, i]
    elif side == "left":
        speed = -u[j, i]
    elif side == "top":
        speed = v[j, i]
    elif side == "bottom":
        speed = -v[j, i]
    return speed


def find_openings(nx, ny, dx, u, v, cell):
    """Makes one entry for every inlet or outlet (for example the
    outlet on the right side). Each entry is a list:
        [kind, side, positions, speeds, flow rate]
    The flow rate is positive when the water goes the right way
    (into an inlet, out of an outlet)."""
    openings = []

    for kind_number in [INLET, OUTLET]:
        if kind_number == INLET:
            kind = "inlet"
        else:
            kind = "outlet"

        for side in ["left", "right", "top", "bottom"]:
            positions = []
            speeds = []
            for j in range(ny):
                for i in range(nx):
                    if cell[j, i] == kind_number:
                        if find_side(cell, i, j, nx, ny) == side:
                            speed = outward_speed(u, v, i, j, side)
                            if kind == "inlet":
                                speed = -speed      # inflow is positive
                            speeds.append(speed)
                            if side == "left" or side == "right":
                                positions.append(j * dx)
                            else:
                                positions.append(i * dx)

            if len(speeds) > 0:
                flow_rate = sum(speeds) * dx
                openings.append([kind, side, positions, speeds, flow_rate])

    return openings


def check_openings(name, openings, cell):
    """Prints the flow rates and returns True if the check passed."""
    passed = True
    flow_in = 0.0
    flow_out = 0.0

    print()
    print(name)
    for opening in openings:
        kind = opening[0]
        side = opening[1]
        flow_rate = opening[4]
        print("  %-6s %-6s flow rate %.6e m^2/s" % (kind, side, flow_rate))
        if kind == "inlet":
            flow_in = flow_in + flow_rate
        else:
            flow_out = flow_out + flow_rate

    # The airfoil box is open at the top and bottom (far field), so the
    # flow in and out do not have to match there.
    if np.any(cell == FARFIELD):
        print("  (far-field box: flow in = flow out is not checked)")
        return True

    if flow_in <= 0:
        print("  FAIL  no water comes in through the inlet")
        return False

    for opening in openings:
        if opening[0] == "outlet":
            share = 100 * opening[4] / flow_in
            if opening[4] > 0:
                print("  PASS  %s outlet carries %.1f%% of the flow"
                      % (opening[1], share))
            else:
                print("  FAIL  %s outlet carries %.1f%% of the flow"
                      % (opening[1], share))
                passed = False

    error = abs(flow_out - flow_in) / flow_in
    if error <= FLUX_TOLERANCE:
        print("  PASS  flow in and out differ by %.2f%%" % (100 * error))
    else:
        print("  FAIL  flow in and out differ by %.2f%%" % (100 * error))
        passed = False

    return passed


def draw_flow(name, nx, ny, dx, u, v, p, cell, openings, folder):
    """Saves one picture with four parts for one simulation."""
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    edges = [-dx / 2, (nx - 0.5) * dx, -dx / 2, (ny - 0.5) * dx]
    wall = (cell == WALL)

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Speed with streamlines. Walls are left blank (gray).
    speed = np.sqrt(u * u + v * v)
    speed_plot = np.ma.masked_where(wall, speed)
    picture = axes[0, 0].imshow(speed_plot, origin="lower", extent=edges)
    figure.colorbar(picture, ax=axes[0, 0], label="speed (m/s)")
    axes[0, 0].set_facecolor("gray")
    u_fluid = np.where(wall, np.nan, u)
    v_fluid = np.where(wall, np.nan, v)
    axes[0, 0].streamplot(x, y, u_fluid, v_fluid, color="white",
                          linewidth=0.6, density=1.2)
    axes[0, 0].set_title("Speed and streamlines")
    axes[0, 0].set_xlabel("x (m)")
    axes[0, 0].set_ylabel("y (m)")

    # 2. Pressure
    pressure_plot = np.ma.masked_where(wall, p)
    picture = axes[0, 1].imshow(pressure_plot, origin="lower",
                                extent=edges, cmap="coolwarm")
    figure.colorbar(picture, ax=axes[0, 1], label="pressure (Pa)")
    axes[0, 1].set_facecolor("gray")
    axes[0, 1].set_title("Pressure")
    axes[0, 1].set_xlabel("x (m)")
    axes[0, 1].set_ylabel("y (m)")

    # 3. Velocity across each opening. A working outlet has a smooth
    #    curve above zero. An outlet stuck at zero acts like a wall.
    for opening in openings:
        positions = np.array(opening[2])
        speeds = np.array(opening[3])
        across = (positions - positions.min()) * 1000      # in mm
        label = opening[0] + " (" + opening[1] + ")"
        axes[1, 0].plot(across, speeds, marker="o", markersize=3,
                        label=label)
    axes[1, 0].axhline(0, color="black", linewidth=0.7)
    axes[1, 0].set_title("Velocity across each opening "
                         "(positive = with the flow)")
    axes[1, 0].set_xlabel("position across the opening (mm)")
    axes[1, 0].set_ylabel("velocity (m/s)")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    # 4. Flow rate through each opening
    labels = []
    rates = []
    colors = []
    for opening in openings:
        labels.append(opening[0] + "\n" + opening[1])
        rates.append(opening[4])
        if opening[0] == "inlet":
            colors.append("green")
        else:
            colors.append("red")
    axes[1, 1].bar(labels, rates, color=colors)
    axes[1, 1].axhline(0, color="black", linewidth=0.7)
    axes[1, 1].set_title("Flow rate in (green) and out (red)")
    axes[1, 1].set_ylabel("flow rate (m^2/s)")
    axes[1, 1].grid(True, axis="y")

    figure.suptitle(name)
    figure.tight_layout()
    figure.savefig(os.path.join(folder, "flow_" + name + ".png"), dpi=130)
    if not SHOW_PICTURES:
        plt.close(figure)


def draw_rms_history(results_folder, plot_folder):
    """One picture per geometry: the RMS at the end of every time step,
    one line per optimizer. A line that climbs means trouble."""
    for geometry in ["water_pipe", "airfoil"]:
        files = sorted(glob.glob(os.path.join(results_folder,
                                              "history_" + geometry + "_*.csv")))
        if len(files) == 0:
            continue

        figure = plt.figure(figsize=(8, 4.5))
        for filename in files:
            data = pd.read_csv(filename)
            name = os.path.basename(filename)
            name = name.replace("history_" + geometry + "_", "")
            name = name.replace(".csv", "")
            plt.semilogy(data["sim_time_s"], data["final_rms"], label=name)
        plt.xlabel("simulated time (s)")
        plt.ylabel("RMS at the end of the step")
        plt.title(geometry + ": RMS of every time step")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_folder,
                                 "rms_history_" + geometry + ".png"), dpi=130)
        if not SHOW_PICTURES:
            plt.close(figure)


def main():
    results_folder = "results"
    plot_folder = os.path.join(results_folder, "plots")
    if not os.path.exists(plot_folder):
        os.makedirs(plot_folder)

    files = sorted(glob.glob(os.path.join(results_folder, "flow_*.csv")))
    if len(files) == 0:
        print("No flow_*.csv files in the results folder.")
        print("Run the C++ program first.")
        return

    names = []
    checks = []
    for filename in files:
        name = os.path.basename(filename)
        name = name.replace("flow_", "").replace(".csv", "")

        nx, ny, dx, u, v, p, cell = read_flow(filename)
        openings = find_openings(nx, ny, dx, u, v, cell)
        passed = check_openings(name, openings, cell)
        draw_flow(name, nx, ny, dx, u, v, p, cell, openings, plot_folder)

        names.append(name)
        checks.append(passed)

    draw_rms_history(results_folder, plot_folder)

    print()
    print("OUTLET CHECK SUMMARY")
    for k in range(len(names)):
        if checks[k]:
            print("  PASS  " + names[k])
        else:
            print("  FAIL  " + names[k])
    print()
    print("Saved pictures in " + plot_folder)

    if SHOW_PICTURES:
        plt.show()


main()
