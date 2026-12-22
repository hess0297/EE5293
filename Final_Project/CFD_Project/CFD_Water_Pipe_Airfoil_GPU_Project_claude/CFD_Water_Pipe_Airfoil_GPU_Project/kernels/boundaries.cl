// Update time-dependent inlet and far-field velocities on the GPU.
// The water inlet has a parabolic profile; air enters uniformly.
// Outlet velocities copy the cell immediately to their left.
__kernel void updateBoundaries(__global double* u, __global double* v,
                               __global double* p,
                               __global const int* cells,
                               int nx, int ny, double speed, int external)
{
    int k = (int)get_global_id(0);
    if (k >= nx * ny) return;
    int i = k / ny;
    int j = k % ny;
    int code = cells[k];

    if (code == WALL)
    {
        u[k] = 0.0;
        v[k] = 0.0;
        p[k] = 0.0;
    }
    if (code == INLET)
    {
        if (external == 1)
        {
            u[k] = speed;
        }
        else
        {
            // The water channel has walls at the top and bottom.
            double y = (double)(j - 1) + 0.5;
            double height = (double)(ny - 2);
            u[k] = 6.0 * speed * y * (height - y) / (height * height);
        }
        v[k] = 0.0;
    }
    if (code == FARFIELD)
    {
        u[k] = speed;
        v[k] = 0.0;
        p[k] = 0.0;
    }
    if (code == OUTLET && i > 0)
    {
        u[k] = u[k - ny];
        v[k] = v[k - ny];
        p[k] = 0.0;
    }
}
