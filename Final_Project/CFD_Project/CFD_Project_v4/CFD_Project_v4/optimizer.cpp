

#include <cmath>
#include "optimizer.h"
using namespace std;

const double TINY = 1e-25;        // a gradient this small counts as zero
const int RESTART_EVERY = 20;     // conjugate gradient restarts this often
const double MIN_IMPROVEMENT = 1e-4; // 0.01% drop in loss counts as stuck
const int PATIENCE = 5;              // stuck iterations in a row allowed

// Armijo rule (EE5239 gradient methods part a): a step alpha along d is
// accepted only if
//     f(x + alpha d) - f(x) <= sigma * alpha * <grad f(x), d>
// with sigma in (0, 1/2). The right side is negative for a descent
// direction, so the loss must drop by at least a fraction sigma of what
// the slope predicts ("sufficient decrease"), not just by any amount.
// The same value is #defined in kernels/physics.cl for coordinate descent.
const double ARMIJO_SIGMA = 1e-4;

/*
    rmsOf: turns the loss into an RMS residual per fluid cell.
    (Each cell's loss is 1/2 of its squared residuals.)
*/
double rmsOf(double loss, int fluidCells){
    return sqrt(2.0 * loss / fluidCells);
}

/*
    armijo: checks the Armijo sufficient decrease condition.
    Precondition:  slope is <grad f(x), d> (below zero), step > 0
    Postcondition: returns true if candidate is a finite loss that is at
                   least sigma * step * |slope| below loss
*/
bool armijo(double candidate, double loss, double step, double slope){
    return isfinite(candidate)
           && candidate - loss <= ARMIJO_SIGMA * step * slope;
}

/*
    lineSearch: backtracking line search with the Armijo rule.
    Tries step s = learningRate, then s/2, s/4, ... (beta = 0.5) until
    the Armijo condition holds.
    Precondition:  gpu holds a search direction; slope is
                   gradient dot direction (below zero)
    Postcondition: if a step passed the Armijo test, the GPU keeps that
                   flow, loss is updated, and true is returned;
                   otherwise nothing changes and false is returned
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
    curvedLineSearch: line search for nonlinear conjugate gradient.
    Conjugate gradient only works well when each step lands close to the
    lowest point along the search direction. Halving a fixed step (as
    lineSearch does) usually stops far from it, and then the conjugate
    directions get worse and worse (the old Fletcher-Reeves version
    stalled and became unstable on the airfoil).
    This version fits a parabola through three facts about the loss along
    the direction: the loss now, its slope now, and the loss at the trial
    step. The bottom of that parabola is the next step to try.
    Precondition:  gpu holds a downhill search direction; slope is
                   gradient dot direction (below zero); step is the first
                   step to try
    Every accepted step must pass the Armijo test.
    Postcondition: if a step passed the Armijo test, the GPU keeps that
                   flow, loss and step are updated, and true is returned;
                   otherwise nothing changes and false is returned
*/
bool curvedLineSearch(Gpu& gpu, const Settings& settings, double& loss,
                      double slope, double& step){
    double trial = step;
    double candidate;
    double curvature;
    double best;
    double bestLoss;

    for(int attempt = 0; attempt < settings.maxLineSearch; attempt++){
        gpu.makeTrial(trial);
        candidate = gpu.trialLoss();

        // Parabola: loss(s) = loss + slope*s + curvature*s^2
        curvature = (candidate - loss - slope * trial) / (trial * trial);

        if(isfinite(candidate) && curvature > 0.0){
            best = -slope / (2.0 * curvature);

            // Do not jump too far from the step that was just tested.
            if(best > 10.0 * trial){
                best = 10.0 * trial;
            }
            if(best < 0.1 * trial){
                best = 0.1 * trial;
            }

            if(armijo(candidate, loss, trial, slope)){
                // The trial step passes the Armijo test. Try the bottom
                // of the parabola too, and keep it if it also passes and
                // is lower.
                gpu.makeTrial(best);
                bestLoss = gpu.trialLoss();
                if(armijo(bestLoss, loss, best, slope)
                   && bestLoss < candidate){
                    gpu.acceptTrial();
                    loss = bestLoss;
                    step = best;
                    return true;
                }
                gpu.makeTrial(trial);
                gpu.acceptTrial();
                loss = candidate;
                step = trial;
                return true;
            }

            // Too far: the bottom of the parabola is closer.
            if(best > 0.5 * trial){
                best = 0.5 * trial;
            }
            trial = best;
        }
        else if(armijo(candidate, loss, trial, slope)){
            // No useful curvature, but the step passes Armijo: keep it.
            gpu.acceptTrial();
            loss = candidate;
            step = trial;
            return true;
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
    double loss;
    double oldLoss;
    double gradientNorm;
    double previousGradientNorm = 0.0;
    double beta;
    double slope;
    double overlap;
    double cgStep = settings.learningRate;   // first CG trial step
    bool accepted;
    int stallCount = 0;
    double improvement;

    convergence.clear();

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
            // One sweep over the 25 color groups, then check the loss.
            gpu.coordinateSweep(settings.learningRate);
            loss = gpu.loss();
            accepted = isfinite(loss) && loss < oldLoss;
        }
        else{
            // Gradient descent and conjugate gradient both start here.
            gradientNorm = gpu.gradient();
            if(!isfinite(gradientNorm)){
                stopWithError("Gradient is not finite");
            }
            if(gradientNorm < TINY){
                break;
            }

            // beta = 0 is plain gradient descent.
            // Conjugate gradient uses the Polak-Ribiere+ beta:
            //     beta = max(0, g.(g - gOld) / gOld.gOld)
            // It drops back to beta = 0 (a gradient step) by itself when
            // the directions stop helping. The Fletcher-Reeves beta used
            // before (g.g / gOld.gOld) stays near 1 when progress slows,
            // so the solver kept taking tiny, useless steps ("jamming").
            // It also restarts with beta = 0 every RESTART_EVERY
            // iterations.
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

            // If the direction does not go downhill, use -gradient.
            slope = gpu.directionSlope();
            if(slope >= 0.0){
                beta = 0.0;
                gpu.makeDirection(0.0);
                slope = -gradientNorm;
            }

            if(method == CONJUGATE_GRADIENT){
                accepted = curvedLineSearch(gpu, settings, loss, slope,
                                            cgStep);

                // If the conjugate direction failed, try -gradient once.
                if(!accepted && beta != 0.0){
                    gpu.makeDirection(0.0);
                    cgStep = settings.learningRate;
                    accepted = curvedLineSearch(gpu, settings, loss,
                                                -gradientNorm, cgStep);
                }
            }
            else{
                accepted = lineSearch(gpu, settings, loss, slope);
            }

            if(accepted){
                gpu.rememberDirection();
                if(method == CONJUGATE_GRADIENT){
                    gpu.rememberGradient();
                }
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
        if (method == COORDINATE_DESCENT && accepted) {
            improvement = (oldLoss - loss) / oldLoss;
            if (improvement < MIN_IMPROVEMENT) {
                stallCount++;
            }
            else {
                stallCount = 0;
            }
            if (stallCount >= PATIENCE) {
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
