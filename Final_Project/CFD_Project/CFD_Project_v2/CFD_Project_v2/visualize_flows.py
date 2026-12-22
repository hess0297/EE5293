
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Cell types used by the C++ program
FLUID = 0
WALL = 1
INLET = 2
OUTLET = 3
FARFIELD = 4

# Results folders
folder = Path(__file__).resolve().parent / "results"
plots = folder / "plots"
plots.mkdir(parents=True, exist_ok=True)

# Maximum allowed difference between inlet and outlet flow
flow_tolerance = 0.05


# Read a CFD result file
def read_flow(filename):

    data = pd.read_csv(filename)

    nx = data["x"].nunique()
    ny = data["y"].nunique()

    dx = data["x"].unique()[1] - data["x"].unique()[0]

    flow = {}

    flow["name"] = filename.stem.replace("flow_", "")
    flow["nx"] = nx
    flow["ny"] = ny
    flow["dx"] = dx

    # Convert CSV columns into 2D arrays
    flow["u"] = data["u"].to_numpy().reshape(ny, nx)
    flow["v"] = data["v"].to_numpy().reshape(ny, nx)
    flow["p"] = data["pressure"].to_numpy().reshape(ny, nx)
    flow["cell"] = data["cell"].to_numpy().reshape(ny, nx)

    return flow


# Calculate flow rates through the boundaries
def check_flow(flow):

    u = flow["u"]
    v = flow["v"]
    cell = flow["cell"]
    dx = flow["dx"]

    # Left inlet
    inlet = cell[:, 0] == INLET
    inlet_flow = np.sum(u[:, 0][inlet]) * dx

    # Right outlet
    right = cell[:, -1] == OUTLET
    right_flow = np.sum(u[:, -1][right]) * dx

    # Top outlet (T-junction)
    top = cell[-1, :] == OUTLET
    top_flow = np.sum(v[-1, :][top]) * dx

    # Bottom outlet, if present
    bottom = cell[0, :] == OUTLET
    bottom_flow = -np.sum(v[0, :][bottom]) * dx

    outlet_flow = right_flow + top_flow + bottom_flow

    print("\n" + flow["name"])
    print("Inlet flow: ", inlet_flow)
    print("Right outlet:", right_flow)
    print("Top outlet:  ", top_flow)

    # Airfoil has open far-field boundaries
    if np.any(cell == FARFIELD):
        print("Far-field case: flow balance not checked")
        return inlet_flow, right_flow, top_flow, bottom_flow

    # Check conservation of mass
    if abs(inlet_flow) > 1e-12:

        error = abs(inlet_flow - outlet_flow) / abs(inlet_flow)

        print("Flow error:", round(error * 100, 2), "%")

        if error <= flow_tolerance:
            print("PASS: Flow is approximately conserved")
        else:
            print("FAIL: Flow is not conserved")

        # Both outlets should carry water
        if top_flow <= 0 or right_flow <= 0:
            print("WARNING: One outlet has no positive outward flow")

    return inlet_flow, right_flow, top_flow, bottom_flow


# Plot the velocity magnitude and flow direction
def plot_velocity(ax, flow):

    u = flow["u"]
    v = flow["v"]
    cell = flow["cell"]

    nx = flow["nx"]
    ny = flow["ny"]
    dx = flow["dx"]

    speed = np.sqrt(u**2 + v**2)

    # Do not display velocity inside solid walls
    speed = np.ma.masked_where(cell == WALL, speed)

    extent = [0, nx * dx, 0, ny * dx]

    image = ax.imshow(
        speed,
        origin="lower",
        extent=extent,
        cmap="viridis"
    )

    plt.colorbar(image, ax=ax, label="Velocity (m/s)")

    # Coordinates of each grid cell
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx

    # Hide solid walls from streamlines
    u_plot = np.ma.masked_where(cell == WALL, u)
    v_plot = np.ma.masked_where(cell == WALL, v)

    try:
        ax.streamplot(
            x, y,
            u_plot, v_plot,
            color="white",
            density=1.0,
            linewidth=0.5
        )
    except ValueError:
        print("Could not draw streamlines for", flow["name"])

    # Show solid geometry in gray
    walls = np.ma.masked_where(cell != WALL, cell)

    ax.imshow(
        walls,
        origin="lower",
        extent=extent,
        cmap="gray",
        vmin=0,
        vmax=2
    )

    ax.set_title("Velocity and Streamlines")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")


# Plot pressure
def plot_pressure(ax, flow):

    pressure = np.ma.masked_where(
        flow["cell"] == WALL,
        flow["p"]
    )

    nx = flow["nx"]
    ny = flow["ny"]
    dx = flow["dx"]

    image = ax.imshow(
        pressure,
        origin="lower",
        extent=[0, nx * dx, 0, ny * dx],
        cmap="coolwarm"
    )

    plt.colorbar(image, ax=ax, label="Pressure (Pa)")

    ax.set_title("Pressure Distribution")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")


# Plot velocity at each pipe opening
def plot_outlets(ax, flow):

    cell = flow["cell"]
    u = flow["u"]
    v = flow["v"]
    dx = flow["dx"]

    # Left inlet
    inlet = cell[:, 0] == INLET
    y = np.where(inlet)[0] * dx

    if len(y) > 0:
        ax.plot(y, u[:, 0][inlet], label="Left inlet")

    # Right outlet
    right = cell[:, -1] == OUTLET
    y = np.where(right)[0] * dx

    if len(y) > 0:
        ax.plot(y, u[:, -1][right], label="Right outlet")

    # Top outlet
    top = cell[-1, :] == OUTLET
    x = np.where(top)[0] * dx

    if len(x) > 0:
        ax.plot(x, v[-1, :][top], label="Top outlet")

    ax.set_title("Velocity at Openings")
    ax.set_xlabel("Position (m)")
    ax.set_ylabel("Outward flow velocity (m/s)")
    ax.grid(True)
    ax.legend()


# Plot flow through each opening
def plot_flow_rates(ax, rates):

    inlet, right, top, bottom = rates

    names = ["Inlet", "Right", "Top", "Bottom"]
    values = [inlet, right, top, bottom]

    ax.bar(names, values)

    ax.set_title("Inlet and Outlet Flow Rates")
    ax.set_ylabel("Flow rate (m²/s)")
    ax.grid(True, axis="y")


# Generate plots for one simulation
def plot_simulation(flow):

    rates = check_flow(flow)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    plot_velocity(axes[0, 0], flow)
    plot_pressure(axes[0, 1], flow)
    plot_outlets(axes[1, 0], flow)
    plot_flow_rates(axes[1, 1], rates)

    fig.suptitle(flow["name"])
    fig.tight_layout()

    filename = plots / ("flow_" + flow["name"] + ".png")

    fig.savefig(filename, dpi=130)
    plt.close(fig)

    print("Saved:", filename.name)


# Compare the final velocity fields
def plot_comparison(flows):

    count = len(flows)

    fig, axes = plt.subplots(
        count, 1,
        figsize=(12, 3.5 * count),
        squeeze=False
    )

    for i in range(count):

        flow = flows[i]
        ax = axes[i, 0]

        plot_velocity(ax, flow)
        ax.set_title(flow["name"])

    fig.tight_layout()

    fig.savefig(plots / "all_final_flows.png", dpi=130)
    plt.close(fig)


# Compare optimizer convergence over time
def plot_history(geometry):

    methods = [
        "coordinate_descent",
        "gradient_descent",
        "nonlinear_conjugate_gradient"
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    found = False

    for method in methods:

        pattern = "history_" + geometry + "_" + method + "_*.csv"

        for filename in sorted(folder.glob(pattern)):

            data = pd.read_csv(filename)

            ax.semilogy(
                data["sim_time_s"],
                data["final_rms"],
                label=filename.stem.replace("history_", "")
            )

            found = True

    if not found:
        plt.close(fig)
        return

    ax.set_title(geometry + " - Optimizer Convergence")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("RMS Residual")
    ax.grid(True)
    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        plots / ("rms_history_" + geometry + ".png"),
        dpi=130
    )

    plt.close(fig)


# Main program
def main():

    files = sorted(folder.glob("flow_*.csv"))

    if len(files) == 0:
        print("No CFD results found in:", folder)
        return

    flows = []

    for filename in files:

        flow = read_flow(filename)

        flows.append(flow)

        plot_simulation(flow)

    plot_comparison(flows)

    plot_history("water_pipe")
    plot_history("airfoil")

    print("\nFinished.")
    print("Plots saved in:", plots)


if __name__ == "__main__":
    main()
