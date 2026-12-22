"""
File:     generate_geometry.py
Author:   Tim Hess
Class:    EE 5239 - Final Project
Date:     12/21/2026

Purpose:  Writes the geometry files for the water pipe (a T-pipe with a
          branch going up) at grid scales 1, 2 and 4, and the bigger
          airfoil files (x2, x4) made from geometry_airfoil.txt.
          Run it from the project folder:
              python generate_geometry.py

Cell numbers: 0 = fluid, 1 = wall, 2 = inlet, 3 = outlet, 4 = far field
The first row in the file is the TOP of the picture.
"""


def save_grid(filename, grid):
    """Writes nx ny on the first line, then one row of cells per line."""
    ny = len(grid)
    nx = len(grid[0])

    outfile = open(filename, "w")
    outfile.write(str(nx) + " " + str(ny) + "\n")
    for j in range(ny):
        line = ""
        for i in range(nx):
            if i > 0:
                line = line + " "
            line = line + str(grid[j][i])
        outfile.write(line + "\n")
    outfile.close()

    print("Created " + filename + ": " + str(nx) + " x " + str(ny))


def make_water_pipe(scale):
    """A horizontal pipe with a branch of the same diameter going up."""
    nx = 80 * scale                    # pipe length in cells
    pipe_height = 24 * scale           # main pipe including its walls
    opening = pipe_height - 2 * scale  # water cells across a pipe
    branch_height = 36 * scale         # height of the vertical branch
    ny = pipe_height + branch_height

    # Start with walls everywhere.
    grid = []
    for j in range(ny):
        row = []
        for i in range(nx):
            row.append(1)
        grid.append(row)

    # Main pipe at the bottom: inlet on the left, outlet on the right.
    main_top = branch_height + scale   # first water row of the main pipe
    main_bottom = ny - scale           # first wall row below it
    for j in range(main_top, main_bottom):
        for i in range(nx):
            grid[j][i] = 0
        grid[j][0] = 2
        grid[j][nx - 1] = 3

    # Vertical branch in the middle, from the top row down into the
    # main pipe.
    branch_left = nx // 2 - opening // 2
    branch_right = branch_left + opening
    for j in range(0, main_top + 1):
        for i in range(branch_left, branch_right):
            grid[j][i] = 0

    # The top row of the branch is the second outlet.
    for i in range(branch_left, branch_right):
        grid[0][i] = 3

    return grid


def read_grid(filename):
    """Reads a geometry file into a list of rows."""
    infile = open(filename, "r")
    sizes = infile.readline().split()
    nx = int(sizes[0])
    ny = int(sizes[1])

    grid = []
    for line in infile:
        values = line.split()
        if len(values) == 0:
            continue
        row = []
        for value in values:
            row.append(int(value))
        grid.append(row)
    infile.close()

    if len(grid) != ny:
        print("ERROR: " + filename + " does not have " + str(ny) + " rows")
        exit(1)
    for row in grid:
        if len(row) != nx:
            print("ERROR: a row in " + filename + " does not have "
                  + str(nx) + " cells")
            exit(1)

    return grid


def enlarge_grid(grid, scale):
    """Makes every cell into a scale x scale block of the same cell."""
    big = []
    for row in grid:
        wide_row = []
        for value in row:
            for k in range(scale):
                wide_row.append(value)
        for k in range(scale):
            big.append(list(wide_row))
    return big


airfoil = read_grid("geometry_airfoil.txt")

for scale in [1, 2, 4]:
    if scale == 1:
        ending = ""
    else:
        ending = "_x" + str(scale)

    save_grid("geometry_water_pipe" + ending + ".txt", make_water_pipe(scale))

    # geometry_airfoil.txt itself is never changed.
    if scale > 1:
        save_grid("geometry_airfoil" + ending + ".txt",
                  enlarge_grid(airfoil, scale))

print("Done.")
