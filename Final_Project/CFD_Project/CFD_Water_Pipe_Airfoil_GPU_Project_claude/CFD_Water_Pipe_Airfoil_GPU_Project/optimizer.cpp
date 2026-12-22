

#include <cmath>
#include "optimizer.h"
using namespace std;

const double TINY = 1e-25;        // a gradient this small counts as zero
const int RESTART_EVERY = 20;     // conjugate gradient restarts this often
const double MIN_IMPROVEMENT = 1e-4; // 0.01% drop in loss counts as stuck
const int PATIENCE = 5;              // stuck iterations in a row allowed

/*
    rmsOf: turns the loss into an RMS residual per fluid cell.
    (Each cell's loss is 1/2 of its squared residuals.)
*/
double rmsOf(double loss, int fluidCells){
    return sqrt(2.0 * loss / fluidCells);
}

/*
    lineSearch: backtracking line search along the current direction.
    Tries step = learningRate, then keeps cutting the step in half until
    the loss goes down.
    Precondition:  gpu holds a search direction
    Postcondition: if a lower loss was found, the GPU keeps that flow,
                   loss is updated, and true is returned;
                   otherwise nothing changes and false is returned
*/
bool lineSearch(Gpu& gpu, const Settings& settings, double& loss){
    double step = settings.learningRate;
    double candidate;

    for(int attempt = 0; attempt < settings.maxLineSearch; attempt++){
        gpu.makeTrial(step);
        candidate = gpu.trialLoss();

        if(isfinite(candidate) && candidate < loss){
            gpu.acceptTrial();
            loss = candidate;
            return true;
        }

        step = step * 0.5;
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
            // One sweep over the 9 color groups, then check the loss.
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
            // Conjugate gradient uses the Fletcher-Reeves beta, and
            // restarts with beta = 0 every RESTART_EVERY iterations.
            beta = 0.0;
            if(method == CONJUGATE_GRADIENT && previousGradientNorm > TINY
               && iteration % RESTART_EVERY != 0){
                beta = gradientNorm / previousGradientNorm;
            }
            gpu.makeDirection(beta);

            // If the direction does not go downhill, use -gradient.
            if(gpu.directionSlope() >= 0.0){
                gpu.makeDirection(0.0);
            }

            accepted = lineSearch(gpu, settings, loss);
            
            // If the conjugate direction failed, try -gradient once.
            if(!accepted && method == CONJUGATE_GRADIENT && beta != 0.0){
                gpu.makeDirection(0.0);
                accepted = lineSearch(gpu, settings, loss);
            }

            if(accepted){
                gpu.rememberDirection();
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
