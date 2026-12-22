from pathlib import Path
import shutil

# Cell labels: 0 = fluid, 1 = wall, 2 = inlet, 3 = outlet, 4 = far field
folder = Path(__file__).resolve().parent


def save_grid(filename, grid):
    ny = len(grid)
    nx = len(grid[0])

    with open(folder / filename, "w") as file:
        file.write(f"{nx} {ny}\n")
        for row in grid:
            file.write(" ".join(str(value) for value in row) + "\n")

    print(f"Created {filename}: {nx} x {ny}")


def make_water_pipe(scale):
    # Original pipe: 80 cells long and 24 cells high.
    nx = 80 * scale
    pipe_height = 24 * scale

    # The vertical branch has the same opening (diameter) as the main
    # pipe. It is 36 cells tall, so the outlet is away from the junction.
    main_opening = pipe_height - 2 * scale
    branch_opening = main_opening
    branch_height = 36 * scale
    ny = pipe_height + branch_height

    # Start with solid walls everywhere.
    grid = [[1 for i in range(nx)] for j in range(ny)]

    # Horizontal pipe: one inlet on the left, one outlet on the right.
    main_top = branch_height + scale
    main_bottom = ny - scale

    for j in range(main_top, main_bottom):
        for i in range(nx):
            grid[j][i] = 0
        grid[j][0] = 2
        grid[j][nx - 1] = 3

    # Vertical branch near the center, opening upward.
    middle = nx // 2
    branch_left = middle - branch_opening // 2
    branch_right = branch_left + branch_opening

    for j in range(0, main_top + 1):
        for i in range(branch_left, branch_right):
            grid[j][i] = 0

    # The upper boundary is the second outlet.
    for i in range(branch_left, branch_right):
        grid[0][i] = 3

    return grid


def read_grid(filename):
    with open(folder / filename) as file:
        nx, ny = map(int, file.readline().split())
        grid = []
        for line in file:
            if line.strip():
                grid.append([int(value) for value in line.split()])

    if len(grid) != ny or any(len(row) != nx for row in grid):
        raise ValueError(f"Incorrect geometry dimensions: {filename}")

    return grid


def enlarge_grid(grid, scale):
    # Nearest-neighbor enlargement preserves all original cell labels.
    big = []
    for row in grid:
        wide_row = []
        for value in row:
            for k in range(scale):
                wide_row.append(value)
        for k in range(scale):
            big.append(wide_row.copy())
    return big


# Keep the existing NACA airfoil geometry unchanged at scale 1.
airfoil = read_grid("geometry_airfoil.txt")

for scale in (1, 2, 4):
    suffix = "" if scale == 1 else f"_x{scale}"
    save_grid(f"geometry_water_pipe{suffix}.txt", make_water_pipe(scale))

    if scale > 1:
        save_grid(f"geometry_airfoil{suffix}.txt", enlarge_grid(airfoil, scale))

print("Done. Original geometry_airfoil.txt was left unchanged.")
print("IMPORTANT: Your CFD solver must support outlets on the TOP edge (not just the right edge).")
