"""Plot the CFD results. Run: pip install numpy pandas matplotlib"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent / "results"
plots = folder / "plots"
plots.mkdir(parents=True, exist_ok=True)

# Plot RMS residual versus iteration for the first time step.
for filename in folder.glob("convergence_*.csv"):
    data = pd.read_csv(filename)
    data = data[data["step"] == 1]
    if data.empty:
        continue
    plt.figure()
    plt.plot(data["iteration"], data["rms"], marker="o")
    plt.xlabel("Optimization iteration")
    plt.ylabel("Navier-Stokes residual RMS")
    plt.title(filename.stem.replace("convergence_", ""))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plots / (filename.stem + ".png"))
    plt.close()

# Plot the final flow speed and pressure fields.
for filename in folder.glob("flow_*.csv"):
    data = pd.read_csv(filename)
    nx = data["x"].nunique()
    ny = data["y"].nunique()
    u = data["u"].to_numpy().reshape(ny, nx)
    v = data["v"].to_numpy().reshape(ny, nx)
    p = data["pressure"].to_numpy().reshape(ny, nx)
    wall = data["cell"].to_numpy().reshape(ny, nx) == 1

    for label, field in [("speed", np.sqrt(u*u + v*v)), ("pressure", p)]:
        plt.figure(figsize=(9, 3))
        plt.imshow(np.ma.masked_where(wall, field), origin="lower", aspect="auto")
        plt.colorbar()
        plt.xlabel("Grid column")
        plt.ylabel("Grid row")
        plt.title(filename.stem + " " + label)
        plt.tight_layout()
        plt.savefig(plots / (filename.stem + "_" + label + ".png"))
        plt.close()

print("Saved plots in", plots)

# Plot the changing inlet/far-field speed during each simulation.
for filename in folder.glob("speed_*.csv"):
    data = pd.read_csv(filename)
    if data.empty:
        continue
    plt.figure()
    plt.plot(data["time_s"], data["boundary_speed_m_s"])
    plt.xlabel("Simulation time (seconds)")
    plt.ylabel("Imposed speed (m/s)")
    plt.title(filename.stem.replace("speed_", ""))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plots / (filename.stem + ".png"))
    plt.close()
