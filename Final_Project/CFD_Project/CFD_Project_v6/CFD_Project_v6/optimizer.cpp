/*
    File:     optimizer.cpp
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  The three optimization methods. Each time step of the
              simulation is one optimization problem: change u, v and p
              until the loss (the Navier-Stokes residuals) is small.
                  - coordinate descent
                  - gradient descent
                  - nonlinear conjugate gradient
              All three use the Armijo rule to accept a step.
*/

#include <cmath>
#include "optimizer.h"
using namespace std;

const double TINY = 1e-25;           // a gradient this small counts as zero
const int RESTART_EVERY = 20;        // conjugate gradient restarts this often
const double MIN_IMPROVEMENT = 1e-4; // 0.01% drop in loss counts as stuck
const int PATIENCE = 5;              // stuck iterations in a row allowed

// Armijo rule (lecture: gradient methods part a). A step alpha along the
// direction d is accepted only if
//     f(x + alpha d) - f(x) <= sigma * alpha * (gradient dot d)
// The right side is negative, so the loss must go down by at least a
// small part (sigma) of what the slope predicts.
// The same number is #defined in kernels/physics.cl for coordinate descent.
const double ARMIJO_SIGMA = 1e-4;

// Function prototypes (only used in this file)
double rmsOf(double loss, int fluidCells);
bool armijo(double candidate, double loss, double step, double slope);
bool lineSearch(Gpu& gpu, const Settings& settings, double& loss,
                double slope);
bool parabolaLineSearch(Gpu& gpu, const Settings& settings, double& loss,
                        double slope, double& step);

/*
    rmsOf: turns the loss into an RMS residual per fluid cell.
    (Each cell's loss is 1/2 of its squared residuals.)
    Precondition:  fluidCells > 0
    Postcondition: returns the RMS residual
*/
double rmsOf(double loss, int fluidCells){
    return sqrt(2.0 * loss / fluidCells);
}

/*
    armijo: checks the Armijo condition.
    Precondition:  slope is gradient dot direction (below zero), step > 0
    Postcondition: returns true if candidate is a real number and the
                   loss went down enough
*/
bool armijo(double candidate, double loss, double step, double slope){
    bool passed = false;

    if(isfinite(candidate)){
        if(candidate - loss <= ARMIJO_SIGMA * step * slope){
            passed = true;
        }
    }

    return passed;
}

/*
    lineSearch: backtracking line search with the Armijo rule
    (used by gradient descent).
    Tries step = learningRate, then half of it, then half again, ...
    until the Armijo condition holds.
    Precondition:  gpu holds a search direction; slope is
                   gradient dot direction (below zero)
    Postcondition: if a step passed, the GPU keeps that flow, loss is
                   updated, and true is returned; otherwise nothing
                   changes and false is returned
*/
bool lineSearch(Gpu& gpu, const Settings& settings, double& loss,
                double slope){
    double step = settings.learningRate;
    double candidate;

    for(int attempt = 0; attempt < settings.maxLineSearch; attempt++){
        gpu.makeTrial(step);
        candidate = gpu.trialLoss();

        if(armijo(candidate, loss, step, slope)){
            gpu.acceptTrial();
            loss = candidate;
            return true;
        }

        step = step * 0.5;
    }

    return false;
}

/*
    parabolaLineSearch: line search for conjugate gradient.
    Conjugate gradient works best when each step lands near the lowest
    point along the direction (the "minimization rule" from the
    lectures). We know three things about the loss along the direction:
        the loss now (loss), its slope now (slope), and the loss at the
        trial step (candidate).
    A parabola  loss + slope*s + curvature*s*s  fits these three facts.
    Its lowest point is at  s = -slope / (2 * curvature).
    This is the same formula as the exact line search for a quadratic
    in the lectures: alpha = -(gradient dot d) / (d' Q d).
    Precondition:  gpu holds a downhill search direction; slope is
                   gradient dot direction (below zero); step is the first
                   step to try
    Postcondition: if a step passed the Armijo test, the GPU keeps that
                   flow, loss and step are updated, and true is returned;
                   otherwise nothing changes and false is returned
*/
bool parabolaLineSearch(Gpu& gpu, const Settings& settings, double& loss,
                        double slope, double& step){
    double trial = step;
    double candidate;
    double curvature;
    double best;
    double bestLoss;

    for(int attempt = 0; attempt < settings.maxLineSearch; attempt++){
        gpu.makeTrial(trial);
        candidate = gpu.trialLoss();
        curvature = (candidate - loss - slope * trial) / (trial * trial);

        if(armijo(candidate, loss, trial, slope)){
            // The trial step is good. If the parabola has a lowest
            // point, try it too and keep whichever loss is lower.
            if(curvature > 0.0){
                best = -slope / (2.0 * curvature);

                // Do not jump too far from the step we just tested.
                if(best > 10.0 * trial){
                    best = 10.0 * trial;
                }
                if(best < 0.1 * trial){
                    best = 0.1 * trial;
                }

                gpu.makeTrial(best);
                bestLoss = gpu.trialLoss();
                if(armijo(bestLoss, loss, best, slope) && bestLoss < candidate){
                    gpu.acceptTrial();
                    loss = bestLoss;
                    step = best;
                    return true;
                }

                // The lowest point was not better: go back to the trial.
                gpu.makeTrial(trial);
            }

            gpu.acceptTrial();
            loss = candidate;
            step = trial;
            return true;
        }

        // The step was too big. Try the lowest point of the parabola,
        // kept between 1/10 and 1/2 of this step. If the loss was not a
        // real number, just cut the step in half.
        if(isfinite(candidate) && curvature > 0.0){
            best = -slope / (2.0 * curvature);
            if(best < 0.1 * trial){
                best = 0.1 * trial;
            }
            if(best > 0.5 * trial){
                best = 0.5 * trial;
            }
            trial = best;
        }
        else{
            trial = trial * 0.5;
        }
    }

    return false;
}

Result optimize(Gpu& gpu, const Settings& settings, int method,
                vector<double>& convergence){
    Result result;
    int fluidCells = gpu.getFluidCells();
    int stallCount = 0;
    double loss;
    double oldLoss;
    double gradientNorm;
    double previousGradientNorm = 0.0;
    double beta;
    double slope;
    double overlap;
    double improvement;
    double cgStep = settings.learningRate;   // first CG trial step
    bool accepted;

    convergence.clear();
    result.iterations = 0;

    loss = gpu.loss();
    if(!isfinite(loss)){
        stopWithError("Initial loss is not finite");
    }
    result.initialRMS = rmsOf(loss, fluidCells);
    convergence.push_back(result.initialRMS);

    for(int iteration = 1; iteration <= settings.maxIterations;
        iteration++){

        // Stop early when the flow is already good enough.
        if(rmsOf(loss, fluidCells) <= settings.tolerance){
            break;
        }

        oldLoss = loss;
        accepted = false;

        if(method == COORDINATE_DESCENT){
            // One sweep over every cell (the Armijo test is inside the
            // GPU kernel), then check that the total loss went down.
            gpu.coordinateSweep(settings.learningRate);
            loss = gpu.loss();
            if(isfinite(loss) && loss < oldLoss){
                accepted = true;
            }
        }
        else{
            // Gradient descent and conjugate gradient both start here.
            gradientNorm = gpu.gradient();       // gradient dot gradient
            if(!isfinite(gradientNorm)){
                stopWithError("Gradient is not finite");
            }
            if(gradientNorm < TINY){
                break;                           // stationary point
            }

            // direction = -gradient + beta * old direction
            // Gradient descent: beta = 0.
            // Conjugate gradient: Polak-Ribiere beta
            //     beta = gradient dot (gradient - old gradient)
            //            / (old gradient dot old gradient)
            // If beta comes out below zero we use 0 (a plain gradient
            // step). Every RESTART_EVERY iterations we also restart with
            // beta = 0.
            beta = 0.0;
            if(method == CONJUGATE_GRADIENT && previousGradientNorm > TINY
               && iteration % RESTART_EVERY != 0){
                overlap = gpu.gradientOverlap();
                beta = (gradientNorm - overlap) / previousGradientNorm;
                if(beta < 0.0 || !isfinite(beta)){
                    beta = 0.0;
                }
            }
            gpu.makeDirection(beta);

            // The direction must go downhill: gradient dot d < 0.
            // If it does not, use -gradient instead.
            slope = gpu.directionSlope();
            if(slope >= 0.0){
                beta = 0.0;
                gpu.makeDirection(0.0);
                slope = -gradientNorm;
            }

            if(method == CONJUGATE_GRADIENT){
                accepted = parabolaLineSearch(gpu, settings, loss, slope,
                                              cgStep);

                // If the conjugate direction failed, try -gradient once.
                if(!accepted && beta != 0.0){
                    gpu.makeDirection(0.0);
                    cgStep = settings.learningRate;
                    accepted = parabolaLineSearch(gpu, settings, loss,
                                                  -gradientNorm, cgStep);
                }
            }
            else{
                accepted = lineSearch(gpu, settings, loss, slope);
            }

            // Save this direction and gradient for the next beta.
            if(accepted){
                gpu.rememberDirection();
                gpu.rememberGradient();
                previousGradientNorm = gradientNorm;
            }
        }

        if(!isfinite(loss)){
            stopWithError("Objective became non-finite");
        }

        result.iterations = iteration;
        convergence.push_back(rmsOf(loss, fluidCells));

        // Coordinate descent can zig-zag: the loss keeps dropping by a
        // tiny amount but never reaches the tolerance. Stop when it has
        // improved by less than MIN_IMPROVEMENT for PATIENCE iterations
        // in a row.
        if(method == COORDINATE_DESCENT && accepted){
            improvement = (oldLoss - loss) / oldLoss;
            if(improvement < MIN_IMPROVEMENT){
                stallCount++;
            }
            else{
                stallCount = 0;
            }
            if(stallCount >= PATIENCE){
                break;
            }
        }

        // No step lowered the loss, so more iterations will not help.
        if(!accepted){
            break;
        }
    }

    result.objective = loss;
    result.finalRMS = rmsOf(loss, fluidCells);
    return result;
}
