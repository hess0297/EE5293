//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - optimizer.cpp
//
// Purpose: The three optimization methods: coordinate descent, gradient
//          descent and nonlinear conjugate gradient. Each time step is one
//          optimization problem: change u, v and p until the loss (the
//          Navier-Stokes residuals) is small.
//****************************************************************************
#include <cmath>
#include <string>
#include <omp.h>
#include "optimizer.h"
using namespace std;

const double TINY = 1e-25;           // a gradient this small counts as zero
const int RESTART_EVERY = 20;        // iterations between restarts of CG
const double MIN_IMPROVEMENT = 0.001; // a smaller drop counts as stalled
const int PATIENCE = 5;              // stalled iterations allowed in a row

// The Armijo rule: a step is accepted only if the loss goes down by at least
// this fraction of what the slope predicts. This must match coordinates.cl.
const double ARMIJO_SIGMA = 1e-4;

// Limits on how much the parabola may change a step.
const double SMALLEST_CHANGE = 0.1;
const double LARGEST_CUT = 0.5;
const double LARGEST_GROWTH = 10.0;

// What conjugate gradient remembers from one iteration to the next.
struct SearchState{
    double oldGradientNorm;         // old gradient dot old gradient
    double step;                    // the last step size that worked
};

// Function prototypes (only used in this file)
double findRms(double loss, int fluidCells);
void checkNumber(double value, const string &name);
bool passesArmijo(double candidate, double loss, double step, double slope);
double findParabolaStep(double slope, double curvature, double smallest,
                        double largest);
bool searchByHalves(Gpu &gpu, const Settings &settings, double slope,
                    double &loss);
void improveTrial(Gpu &gpu, double loss, double slope, double curvature,
                  double &trial, double &candidate);
bool searchByParabola(Gpu &gpu, const Settings &settings, double slope,
                      double &step, double &loss);
double findBeta(Gpu &gpu, double gradientNorm, double oldGradientNorm,
                int iteration);
bool runCoordinateStep(Gpu &gpu, const Settings &settings, double &loss);
bool runGradientStep(Gpu &gpu, const Settings &settings, int method,
                     int iteration, SearchState &state, double &loss);

//****************************************************************************
// Purpose: Lower the loss of the flow on the GPU for one time step.
//
// Parameters: gpu       - holds the flow
//             settings  - the simulation
//             method    - COORDINATE_DESCENT, GRADIENT_DESCENT or
//                         CONJUGATE_GRADIENT
//             residuals - filled with the RMS before the first iteration and
//                         after each iteration
//             seconds   - filled with the time when each RMS was reached
//
// Pre:  The boundaries on the GPU are set for this time step. residuals and
//       seconds have room for settings.maxIterations + 1 values.
//
// Post: The improved flow is on the GPU. Returns what the optimizer did.
//       Ends the program if the loss is not a real number.
//****************************************************************************
Result optimize(Gpu &gpu, const Settings &settings, int method,
                double residuals[], double seconds[]){
    Result result = {0, 0.0, 0.0, 0.0, 0.0, STOP_LIMIT};
    SearchState state = {0.0, settings.learningRate};
    int fluidCells = gpu.getFluidCells();
    int stallCount = 0;
    double startTime = omp_get_wtime();
    double loss = gpu.findLoss();
    double oldLoss = 0.0;
    double rms = 0.0;
    bool isImproving = true;

    checkNumber(loss, "Starting loss");
    rms = findRms(loss, fluidCells);
    result.initialRms = rms;
    residuals[0] = rms;
    seconds[0] = omp_get_wtime() - startTime;

    while(result.iterations < settings.maxIterations
          && rms > settings.tolerance && isImproving){
        oldLoss = loss;
        result.iterations++;

        if(method == COORDINATE_DESCENT){
            isImproving = runCoordinateStep(gpu, settings, loss);
        }
        else{
            isImproving = runGradientStep(gpu, settings, method,
                                          result.iterations, state, loss);
        }

        checkNumber(loss, "Loss");
        rms = findRms(loss, fluidCells);
        residuals[result.iterations] = rms;
        seconds[result.iterations] = omp_get_wtime() - startTime;

        // An optimizer can keep improving by a tiny amount without ever
        // reaching the tolerance, so stop after a few stalls in a row.
        if(isImproving){
            if((oldLoss - loss) / oldLoss < MIN_IMPROVEMENT){
                stallCount++;
            }
            else{
                stallCount = 0;
            }
            isImproving = (stallCount < PATIENCE);
        }
    }

    if(rms <= settings.tolerance){
        result.stopReason = STOP_TOLERANCE;
    }
    else if(stallCount >= PATIENCE){
        result.stopReason = STOP_STALLED;
    }
    else if(!isImproving){
        result.stopReason = STOP_NO_STEP;
    }

    result.finalRms = rms;
    result.seconds = seconds[result.iterations];
    result.loss = loss;
    return result;
}// end optimize

//****************************************************************************
// Purpose: Turn the loss into the RMS residual of a fluid cell. The loss of
//          a cell is 1/2 of its squared residuals.
//
// Parameters: loss       - the total loss
//             fluidCells - number of fluid cells
//
// Pre:  fluidCells > 0 (loadGeometry checks this)
//
// Post: Returns the RMS.
//****************************************************************************
double findRms(double loss, int fluidCells){
    return sqrt(2.0 * loss / fluidCells);
}// end findRms

//****************************************************************************
// Purpose: Check that a value is a real number.
//
// Parameters: value - the value to check
//             name  - what the value is, for the error message
//
// Pre:  None
//
// Post: Ends the program if the value is infinite or not a number.
//****************************************************************************
void checkNumber(double value, const string &name){
    if(!isfinite(value)){
        stopWithError(name + " is not a real number");
    }
}// end checkNumber

//****************************************************************************
// Purpose: Check the Armijo rule for a step.
//
// Parameters: candidate - the loss after the step
//             loss      - the loss before the step
//             step      - the step size
//             slope     - gradient dot direction
//
// Pre:  step > 0 and slope < 0
//
// Post: Returns true if the loss went down enough.
//****************************************************************************
bool passesArmijo(double candidate, double loss, double step, double slope){
    return isfinite(candidate)
           && candidate - loss <= ARMIJO_SIGMA * step * slope;
}// end passesArmijo

//****************************************************************************
// Purpose: Find the step to the lowest point of a parabola. This is the
//          exact line search of a quadratic function.
//
// Parameters: slope     - the slope of the parabola at step 0
//             curvature - the number in front of step ^ 2
//             smallest  - the smallest step to return
//             largest   - the largest step to return
//
// Pre:  curvature > 0
//
// Post: Returns the step.
//****************************************************************************
double findParabolaStep(double slope, double curvature, double smallest,
                        double largest){
    double step = -slope / (2.0 * curvature);

    if(step < smallest){
        step = smallest;
    }
    else if(step > largest){
        step = largest;
    }

    return step;
}// end findParabolaStep

//****************************************************************************
// Purpose: The line search of gradient descent. The step is cut in half
//          until the Armijo rule accepts it.
//
// Parameters: gpu      - holds the flow and the direction
//             settings - the simulation
//             slope    - gradient dot direction
//             loss     - the loss, updated if a step is accepted
//
// Pre:  slope < 0
//
// Post: Returns true if a step was accepted. The GPU then has the new flow.
//****************************************************************************
bool searchByHalves(Gpu &gpu, const Settings &settings, double slope,
                    double &loss){
    int attempt = 0;
    double step = settings.learningRate;
    double candidate = 0.0;
    bool isAccepted = false;

    while(attempt < settings.maxLineSearch && !isAccepted){
        gpu.makeTrial(step);
        candidate = gpu.findTrialLoss();

        if(passesArmijo(candidate, loss, step, slope)){
            gpu.acceptTrial();
            loss = candidate;
            isAccepted = true;
        }

        step = step * 0.5;
        attempt++;
    }

    return isAccepted;
}// end searchByHalves

//****************************************************************************
// Purpose: Try to replace a good step with an even better one, at the lowest
//          point of the parabola.
//
// Parameters: gpu       - holds the flow and the direction
//             loss      - the loss before the step
//             slope     - gradient dot direction
//             curvature - the curvature of the parabola
//             trial     - the good step, updated if a better one is found
//             candidate - the loss of the trial, updated with it
//
// Pre:  curvature > 0
//
// Post: The trial flow on the GPU matches trial and candidate.
//****************************************************************************
void improveTrial(Gpu &gpu, double loss, double slope, double curvature,
                  double &trial, double &candidate){
    double best = findParabolaStep(slope, curvature, SMALLEST_CHANGE * trial,
                                   LARGEST_GROWTH * trial);
    double bestLoss = 0.0;

    gpu.makeTrial(best);
    bestLoss = gpu.findTrialLoss();

    if(passesArmijo(bestLoss, loss, best, slope) && bestLoss < candidate){
        trial = best;
        candidate = bestLoss;
    }
    else{
        gpu.makeTrial(trial);       // go back to the first step
    }
}// end improveTrial

//****************************************************************************
// Purpose: The line search of conjugate gradient, which needs steps close to
//          the lowest point. The loss, its slope and the loss of one trial
//          step are enough to draw a parabola:
//              loss + slope * step + curvature * step ^ 2
//
// Parameters: gpu      - holds the flow and the direction
//             settings - the simulation
//             slope    - gradient dot direction
//             step     - the first step to try, updated if one is accepted
//             loss     - the loss, updated if a step is accepted
//
// Pre:  slope < 0 and step > 0
//
// Post: Returns true if a step was accepted. The GPU then has the new flow.
//****************************************************************************
bool searchByParabola(Gpu &gpu, const Settings &settings, double slope,
                      double &step, double &loss){
    int attempt = 0;
    double trial = step;
    double candidate = 0.0;
    double curvature = 0.0;
    bool isAccepted = false;

    while(attempt < settings.maxLineSearch && !isAccepted){
        gpu.makeTrial(trial);
        candidate = gpu.findTrialLoss();
        curvature = (candidate - loss - slope * trial) / (trial * trial);

        if(passesArmijo(candidate, loss, trial, slope)){
            if(curvature > 0.0){
                improveTrial(gpu, loss, slope, curvature, trial, candidate);
            }
            gpu.acceptTrial();
            loss = candidate;
            step = trial;
            isAccepted = true;
        }
        else if(isfinite(candidate) && curvature > 0.0){
            trial = findParabolaStep(slope, curvature,
                                     SMALLEST_CHANGE * trial,
                                     LARGEST_CUT * trial);
        }
        else{
            trial = trial * 0.5;
        }

        attempt++;
    }

    return isAccepted;
}// end searchByParabola

//****************************************************************************
// Purpose: Calculate the Polak-Ribiere beta of conjugate gradient:
//              gradient dot (gradient - old gradient)
//              / (old gradient dot old gradient)
//
// Parameters: gpu             - holds both gradients
//             gradientNorm    - gradient dot gradient
//             oldGradientNorm - old gradient dot old gradient, or 0 if there
//                               is no old gradient
//             iteration       - the iteration number, starting at 1
//
// Pre:  None
//
// Post: Returns beta. Returns 0 (a gradient descent step) if beta is
//       negative or if it is time to restart.
//****************************************************************************
double findBeta(Gpu &gpu, double gradientNorm, double oldGradientNorm,
                int iteration){
    double beta = 0.0;

    if(oldGradientNorm > TINY && iteration % RESTART_EVERY != 0){
        beta = (gradientNorm - gpu.findGradientOverlap()) / oldGradientNorm;
        if(beta < 0.0 || !isfinite(beta)){
            beta = 0.0;
        }
    }

    return beta;
}// end findBeta

//****************************************************************************
// Purpose: Do one iteration of coordinate descent. The Armijo rule is
//          checked on the GPU, in coordinates.cl.
//
// Parameters: gpu      - holds the flow
//             settings - the simulation
//             loss     - the loss, which is updated
//
// Pre:  None
//
// Post: Returns true if the loss went down.
//****************************************************************************
bool runCoordinateStep(Gpu &gpu, const Settings &settings, double &loss){
    double oldLoss = loss;

    gpu.sweepCoordinates(settings.learningRate);
    loss = gpu.findLoss();

    return loss < oldLoss;
}// end runCoordinateStep

//****************************************************************************
// Purpose: Do one iteration of gradient descent or conjugate gradient.
//          Gradient descent is the same as conjugate gradient with beta = 0.
//
// Parameters: gpu       - holds the flow
//             settings  - the simulation
//             method    - GRADIENT_DESCENT or CONJUGATE_GRADIENT
//             iteration - the iteration number, starting at 1
//             state     - what conjugate gradient remembers
//             loss      - the loss, updated if a step is accepted
//
// Pre:  None
//
// Post: Returns true if a step was accepted.
//****************************************************************************
bool runGradientStep(Gpu &gpu, const Settings &settings, int method,
                     int iteration, SearchState &state, double &loss){
    double gradientNorm = gpu.findGradient();
    double beta = 0.0;
    double slope = 0.0;
    bool isAccepted = false;

    checkNumber(gradientNorm, "Gradient");

    if(gradientNorm >= TINY){
        if(method == CONJUGATE_GRADIENT){
            beta = findBeta(gpu, gradientNorm, state.oldGradientNorm,
                            iteration);
        }
        gpu.makeDirection(beta);
        slope = gpu.findDirectionSlope();

        // The direction must go downhill. If not, use -gradient.
        if(slope >= 0.0){
            beta = 0.0;
            gpu.makeDirection(beta);
            slope = -gradientNorm;
        }

        if(method == CONJUGATE_GRADIENT){
            isAccepted = searchByParabola(gpu, settings, slope, state.step,
                                          loss);

            // If the conjugate direction failed, try -gradient once.
            if(!isAccepted && beta > 0.0){
                gpu.makeDirection(0.0);
                state.step = settings.learningRate;
                isAccepted = searchByParabola(gpu, settings, -gradientNorm,
                                              state.step, loss);
            }
        }
        else{
            isAccepted = searchByHalves(gpu, settings, slope, loss);
        }

        if(isAccepted){
            gpu.saveDirection();
            gpu.saveGradient();
            state.oldGradientNorm = gradientNorm;
        }
    }

    return isAccepted;
}// end runGradientStep
