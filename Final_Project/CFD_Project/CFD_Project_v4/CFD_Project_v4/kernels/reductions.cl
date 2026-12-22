// Sum blocks of 128 numbers. Repeating this kernel produces one total.
__kernel void sumBlocks(__global const double* numbers,
                        __global double* totals, int count)
{
    int block = (int)get_global_id(0);
    int first = block * 128;
    double sum = 0.0;

    for (int i = 0; i < 128; i++)
    {
        int k = first + i;
        if (k < count) sum += numbers[k];
    }
    totals[block] = sum;
}

// Each work item calculates one partial dot product on the GPU.
__kernel void dotBlocks(__global const double* a,
                        __global const double* b,
                        __global double* totals, int count)
{
    int block = (int)get_global_id(0);
    int first = block * 128;
    double sum = 0.0;

    for (int i = 0; i < 128; i++)
    {
        int k = first + i;
        if (k < count) sum += a[k] * b[k];
    }
    totals[block] = sum;
}
