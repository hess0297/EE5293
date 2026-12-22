//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - Flow.h
//
// Purpose: The Flow class. It holds the grid on the CPU: the type, velocity
//          and pressure of every cell.
//
//          The grid has nx columns and ny rows, but it is stored in
//          one-dimensional arrays because that is what the GPU uses.
//          Cell (i, j) is stored at position i * ny + j.
//****************************************************************************
#ifndef FLOW_H
#define FLOW_H

class Flow{
    public:
        Flow();
        Flow(const Flow &orig);
        ~Flow();
        Flow &operator=(const Flow &rhs);

        void setSize(int nx, int ny);
        void setCell(int k, int type);
        void setValues(int k, double u, double v, double p);

        int getNx() const {return nx;}
        int getNy() const {return ny;}
        int getCount() const {return nx * ny;}
        int getIndex(int i, int j) const {return i * ny + j;}
        int getCell(int k) const {return cells[k];}
        double getU(int k) const {return u[k];}
        double getV(int k) const {return v[k];}
        double getP(int k) const {return p[k];}
        bool isType(int i, int j, int type) const;
        int countCells(int type) const;

        // The whole arrays, for copying to and from the GPU.
        const int *getCellArray() const {return cells;}
        double *getUArray() const {return u;}
        double *getVArray() const {return v;}
        double *getPArray() const {return p;}

    private:
        int nx;                     // number of columns
        int ny;                     // number of rows
        int *cells;                 // cell types
        double *u;                  // x velocity, m/s
        double *v;                  // y velocity, m/s
        double *p;                  // pressure, Pa

        void makeArrays();
        void deleteArrays();
        void copyFrom(const Flow &other);
};// end Flow

#endif
