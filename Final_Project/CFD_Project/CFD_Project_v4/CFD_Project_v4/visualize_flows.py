"""
visualize_flows.py - shows the final flow of every simulation.

Run it from the project folder after the C++ program has finished:

    pip install numpy pandas matplotlib
    python visualize_flows.py            # save the pictures
    python visualize_flows.py --show     # also open them in windows

It reads every results/flow_*.csv and makes, in results/plots/:

  flow_<name>.png        speed with streamlines, pressure, and the outlet
                         check (velocity across each outlet + flow rates)
  all_final_flows.png    the speed of every simulation side by side
  rms_history_<geometry>.png
                         RMS residual at every time step for each optimizer
                         (a method that is going unstable climbs here)

It also prints an OUTLET CHECK table. For the water pipe with the vertical
branch it confirms that water leaves through BOTH outlets and that the
flow in equals the flow out.

Coordinates: x goes right, y goes up. The first line of a geometry file is
the top of the picture, so a branch drawn going up has v > 0.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

FLUID, WALL, INLET, OUTLET, FARFIELD = 0, 1, 2, 3, 4

# A mass balance error below this counts as a pass.
FLUX_TOLERANCE = 0.05          # 5 percent


def read_flow(filename):
    """Read one flow_*.csv into 2D arrays indexed [j, i] (row 0 = bottom)."""
    data = pd.read_csv(filename)
    nx = data["x"].nunique()
    ny = data["y"].nunique()
    xs = np.sort(data["x"].unique())
    dx = xs[1] - xs[0] if nx > 1 else 1.0

    # output.cpp writes j in the outer loop and i in the inner loop.
    def grid(column):
        return data[column].to_numpy().reshape(ny, nx)

    return {
        "name": Path(filename).stem.replace("flow_", ""),
        "nx": nx, "ny": ny, "dx": dx,
        "u": grid("u"), "v": grid("v"), "p": grid("pressure"),
        "cell": grid("cell").astype(int),
    }


def find_openings(flow):
    """
    Group the inlet and outlet cells into openings.
    Returns a list of dicts: kind ('inlet'/'outlet'), side
    ('left'/'right'/'top'/'bottom'), the cells, and the flow rate
    (positive = into the pipe for inlets, out of the pipe for outlets).
    """
    cell, u, v = flow["cell"], flow["u"], flow["v"]
    ny, nx, dx = flow["ny"], flow["nx"], flow["dx"]
    groups = {}

    for j in range(ny):
        for i in range(nx):
            code = cell[j, i]
            if code not in (INLET, OUTLET):
                continue

            # The side of the pipe is where the fluid is NOT: an outlet
            # with fluid to its left is on the right side, and so on.
            if i > 0 and cell[j, i - 1] == FLUID:
                side, normal = "right", (1, 0)
            elif i < nx - 1 and cell[j, i + 1] == FLUID:
                side, normal = "left", (-1, 0)
            elif j > 0 and cell[j - 1, i] == FLUID:
                side, normal = "top", (0, 1)
            elif j < ny - 1 and cell[j + 1, i] == FLUID:
                side, normal = "bottom", (0, -1)
            else:
                continue                       # corner cell, no fluid

            kind = "inlet" if code == INLET else "outlet"
            key = (kind, side)
            groups.setdefault(key, {"kind": kind, "side": side,
                                    "normal": normal, "cells": []})
            groups[key]["cells"].append((j, i))

    openings = []
    for group in groups.values():
        nxo, nyo = group["normal"]
        outward = []
        for (j, i) in group["cells"]:
            outward.append(u[j, i] * nxo + v[j, i] * nyo)
        outward = np.array(outward)
        # Velocity across the opening, sorted along the opening.
        if group["side"] in ("left", "right"):
            position = np.array([j for (j, i) in group["cells"]]) * dx
        else:
            position = np.array([i for (j, i) in group["cells"]]) * dx
        order = np.argsort(position)
        flux = outward.sum() * dx
        if group["kind"] == "inlet":
            flux = -flux                       # inflow counts positive
        openings.append({
            "kind": group["kind"], "side": group["side"],
            "position": position[order], "outward": outward[order],
            "flux": flux, "cells": len(group["cells"]),
        })
    openings.sort(key=lambda o: (o["kind"] != "inlet", o["side"]))
    return openings


def outlet_check(flow, openings):
    """Print the flow rates and return (passed, message)."""
    inflow = sum(o["flux"] for o in openings if o["kind"] == "inlet")
    outlets = [o for o in openings if o["kind"] == "outlet"]
    outflow = sum(o["flux"] for o in outlets)
    farfield = np.any(flow["cell"] == FARFIELD)

    print(f"\n{flow['name']}")
    for o in openings:
        word = "in " if o["kind"] == "inlet" else "out"
        print(f"  {o['kind']:6s} {o['side']:6s} ({o['cells']:3d} cells): "
              f"{word} {o['flux']: .6e} m^2/s")

    if farfield:
        # The airfoil box is open at the top and bottom, so in = out does
        # not have to hold through the inlet and outlet alone.
        print("  (far-field box: in/out balance not checked)")
        return True, "far-field"

    if abs(inflow) < 1e-15:
        print("  FAIL  no flow through the inlet")
        return False, "no inflow"

    error = abs(outflow - inflow) / abs(inflow)
    passed = True
    for o in outlets:
        share = o["flux"] / inflow
        status = "PASS" if o["flux"] > 0 else "FAIL"
        if o["flux"] <= 0:
            passed = False
        print(f"  {status}  {o['side']} outlet carries {100 * share:5.1f}% "
              f"of the inflow")
    status = "PASS" if error <= FLUX_TOLERANCE else "FAIL"
    if error > FLUX_TOLERANCE:
        passed = False
    print(f"  {status}  in - out mismatch {100 * error:.2f}% "
          f"(limit {100 * FLUX_TOLERANCE:.0f}%)")
    return passed, f"mismatch {100 * error:.1f}%"


def draw_cells(ax, flow, extent):
    """Gray walls, colored inlet/outlet/far-field cells on top of a plot."""
    cell = flow["cell"]
    overlay = np.full(cell.shape, np.nan)
    overlay[cell == WALL] = 0
    overlay[cell == INLET] = 1
    overlay[cell == OUTLET] = 2
    overlay[cell == FARFIELD] = 3
    colors = ListedColormap(["0.55", "tab:green", "tab:red", "tab:purple"])
    ax.imshow(np.ma.masked_invalid(overlay), origin="lower", extent=extent,
              cmap=colors, vmin=0, vmax=3, interpolation="nearest")


def speed_panel(ax, flow, title, colorbar=True):
    """Speed colors with streamlines. Returns the image."""
    nx, ny, dx = flow["nx"], flow["ny"], flow["dx"]
    u, v, cell = flow["u"], flow["v"], flow["cell"]
    solid = cell == WALL
    speed = np.sqrt(u * u + v * v)
    extent = [-dx / 2, (nx - 0.5) * dx, -dx / 2, (ny - 0.5) * dx]

    image = ax.imshow(np.ma.masked_where(solid, speed), origin="lower",
                      extent=extent, cmap="viridis", interpolation="nearest")
    if colorbar:
        plt.colorbar(image, ax=ax, label="speed (m/s)", shrink=0.85)

    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    us = np.where(solid, np.nan, u)
    vs = np.where(solid, np.nan, v)
    try:
        ax.streamplot(x, y, us, vs, color="white", linewidth=0.6,
                      density=1.2, arrowsize=0.7)
    except ValueError:
        pass                                   # flow too small to trace
    draw_cells(ax, flow, extent)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    return image


def flow_figure(flow, openings, check_text, plots):
    """One picture per simulation: speed, pressure and outlet profiles."""
    nx, ny, dx = flow["nx"], flow["ny"], flow["dx"]
    extent = [-dx / 2, (nx - 0.5) * dx, -dx / 2, (ny - 0.5) * dx]
    wide = nx > 1.8 * ny

    if wide:
        fig = plt.figure(figsize=(13, 9))
        grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.9])
        ax_speed = fig.add_subplot(grid[0, :])
        ax_pressure = fig.add_subplot(grid[1, :])
        ax_profile = fig.add_subplot(grid[2, 0])
        ax_flux = fig.add_subplot(grid[2, 1])
    else:
        fig = plt.figure(figsize=(14, 9))
        grid = fig.add_gridspec(2, 2, height_ratios=[1.4, 0.8])
        ax_speed = fig.add_subplot(grid[0, 0])
        ax_pressure = fig.add_subplot(grid[0, 1])
        ax_profile = fig.add_subplot(grid[1, 0])
        ax_flux = fig.add_subplot(grid[1, 1])

    speed_panel(ax_speed, flow, "Speed and streamlines "
                "(gray wall, green inlet, red outlet)")

    solid = flow["cell"] == WALL
    image = ax_pressure.imshow(np.ma.masked_where(solid, flow["p"]),
                               origin="lower", extent=extent,
                               cmap="coolwarm", interpolation="nearest")
    plt.colorbar(image, ax=ax_pressure, label="pressure (Pa)", shrink=0.85)
    draw_cells(ax_pressure, flow, extent)
    ax_pressure.set_title("Pressure", fontsize=9)
    ax_pressure.set_xlabel("x (m)")
    ax_pressure.set_ylabel("y (m)")
    ax_pressure.set_aspect("equal")

    # Velocity across every opening. A working outlet has a smooth,
    # positive (outward) profile. An outlet stuck at zero acts like a wall.
    for o in openings:
        sign = -1 if o["kind"] == "inlet" else 1
        style = "--" if o["kind"] == "inlet" else "-o"
        across = o["position"] - o["position"].min()
        ax_profile.plot(across * 1000, sign * o["outward"], style,
                        markersize=3, label=f"{o['kind']} ({o['side']})")
    ax_profile.axhline(0, color="black", linewidth=0.7)
    ax_profile.set_xlabel("position across the opening (mm)")
    ax_profile.set_ylabel("velocity through it (m/s)")
    ax_profile.set_title("Velocity across each inlet and outlet "
                         "(positive = with the flow)", fontsize=9)
    ax_profile.grid(True, alpha=0.3)
    ax_profile.legend(fontsize=8)

    labels = [f"{o['kind']}\n{o['side']}" for o in openings]
    values = [o["flux"] for o in openings]
    colors = ["tab:green" if o["kind"] == "inlet" else "tab:red"
              for o in openings]
    ax_flux.bar(labels, values, color=colors)
    ax_flux.axhline(0, color="black", linewidth=0.7)
    ax_flux.set_ylabel("flow rate (m^2/s, per unit depth)")
    ax_flux.set_title(f"Flow in vs out: {check_text}", fontsize=9)
    ax_flux.grid(True, axis="y", alpha=0.3)

    fig.suptitle(flow["name"], fontsize=12)
    fig.tight_layout()
    fig.savefig(plots / f"flow_{flow['name']}.png", dpi=130)
    return fig


def overview_figure(flows, plots):
    """All final flows in one picture."""
    count = len(flows)
    columns = min(3, count)
    rows = (count + columns - 1) // columns
    first = flows[0]
    ratio = first["ny"] / first["nx"]
    fig, axes = plt.subplots(rows, columns, squeeze=False,
                             figsize=(5.5 * columns, 5.5 * ratio * rows + 1.2))
    for k, flow in enumerate(flows):
        speed_panel(axes[k // columns][k % columns], flow, flow["name"])
    for k in range(count, rows * columns):
        axes[k // columns][k % columns].axis("off")
    fig.suptitle("Final flow speed of every simulation", fontsize=13)
    fig.tight_layout()
    fig.savefig(plots / "all_final_flows.png", dpi=120)
    return fig


def history_figures(folder, plots):
    """RMS at every time step, one line per optimizer."""
    figures = []
    methods = ("coordinate_descent", "gradient_descent",
               "nonlinear_conjugate_gradient")
    runs = {}
    for filename in sorted(folder.glob("history_*.csv")):
        name = filename.stem.replace("history_", "")
        for method in methods:
            mark = "_" + method + "_"
            if mark in name:
                geometry, rest = name.split(mark, 1)
                label = method + " " + rest
                runs.setdefault(geometry, []).append((label, filename))
                break
    for geometry, entries in sorted(runs.items()):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for label, filename in entries:
            data = pd.read_csv(filename)
            ax.semilogy(data["sim_time_s"], data["final_rms"], label=label)
        ax.set_xlabel("simulated time (s)")
        ax.set_ylabel("RMS residual at the end of the step")
        ax.set_title(f"{geometry}: does each optimizer stay converged?")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plots / f"rms_history_{geometry}.png", dpi=130)
        figures.append(fig)
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=None,
                        help="results folder (default: ./results next to "
                             "this script)")
    parser.add_argument("--show", action="store_true",
                        help="open the pictures in windows")
    args = parser.parse_args()

    folder = Path(args.results) if args.results else \
        Path(__file__).resolve().parent / "results"
    plots = folder / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    files = sorted(folder.glob("flow_*.csv"))
    if not files:
        print(f"No flow_*.csv files in {folder}. Run the C++ program first.")
        return

    flows = []
    results = []
    for filename in files:
        flow = read_flow(filename)
        openings = find_openings(flow)
        passed, text = outlet_check(flow, openings)
        figure = flow_figure(flow, openings, text, plots)
        if not args.show:
            plt.close(figure)
        flows.append(flow)
        results.append((flow["name"], passed))

    figure = overview_figure(flows, plots)
    if not args.show:
        plt.close(figure)
    for figure in history_figures(folder, plots):
        if not args.show:
            plt.close(figure)

    print("\nOUTLET CHECK SUMMARY")
    for name, passed in results:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
    print(f"\nSaved pictures in {plots}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
