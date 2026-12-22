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

// Stop when the loss changes by less than this fraction. This is the high
// precision choice of epsilon in Lecture 5, page 39.
const double EPSILON = 1e-10;

// The Armijo rule: a step is accepted only if the loss goes down by at least
// this fraction of what the slope predicts. This must match coordinates.cl.
const double ARMIJO_SIGMA = 1e-4;

// Function prototypes (only used in this file)
double findRms(double loss, int fluidCells);
void checkNumber(double value, const string &name);
bool passesArmijo(double candidate, double loss, double step, double slope);
bool searchByHalves(Gpu &gpu, const Settings &settings, double slope,
                    double step, double &loss);
double findExactStep(Gpu &gpu, double slope, double trial, double loss);
double findBeta(Gpu &gpu, double gradientNorm, double oldSlope);
bool runCoordinateStep(Gpu &gpu, const Settings &settings, double &loss);
bool runGradientStep(Gpu &gpu, const Settings &settings, int method,
                     double &oldSlope, double &loss);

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
    double oldSlope = 0.0;          // 0 means there is no old direction
    int fluidCells = gpu.getFluidCells();
    bool isStalled = false;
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
          && rms > settings.tolerance && isImproving && !isStalled){
        oldLoss = loss;
        result.iterations++;

        if(method == COORDINATE_DESCENT){
            isImproving = runCoordinateStep(gpu, settings, loss);
        }
        else{
            isImproving = runGradientStep(gpu, settings, method, oldSlope,
                                          loss);
        }

        checkNumber(loss, "Loss");
        rms = findRms(loss, fluidCells);
        residuals[result.iterations] = rms;
        seconds[result.iterations] = omp_get_wtime() - startTime;

        isStalled = isImproving && (oldLoss - loss) / oldLoss <= EPSILON;
    }

    if(rms <= settings.tolerance){
        result.stopReason = STOP_TOLERANCE;
    }
    else if(isStalled){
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
// Purpose: The Armijo rule. The step is cut in half until the loss goes down
//          enough.
//
// Parameters: gpu      - holds the flow and the direction
//             settings - the simulation
//             slope    - gradient dot direction
//             step     - the first step to try
//             loss     - the loss, updated if a step is accepted
//
// Pre:  slope < 0 and step > 0
//
// Post: Returns true if a step was accepted. The GPU then has the new flow.
//****************************************************************************
bool searchByHalves(Gpu &gpu, const Settings &settings, double slope,
                    double step, double &loss){
    int attempt = 0;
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
// Purpose: Find the step of conjugate gradient with the exact line search of
//          a quadratic function (Lecture 3, page 43):
//              step = -(d dot g) / (d dot Q * d)
//          The loss is not quadratic, so it is treated as a quadratic near
//          the current flow (gradient methods part a, page 21). Then
//              loss(step) = loss + (d dot g) * step
//                           + 1/2 * (d dot Q * d) * step ^ 2
//          and the loss of one trial step gives d dot Q * d.
//
// Parameters: gpu   - holds the flow and the direction d
//             slope - d dot g, where g is the gradient
//             trial - the trial step
//             loss  - the loss before the step
//
// Pre:  slope < 0 and trial > 0
//
// Post: Returns the step. Returns trial if d dot Q * d is not positive,
//       because the formula needs a positive number.
//****************************************************************************
double findExactStep(Gpu &gpu, double slope, double trial, double loss){
    double trialLoss = 0.0;
    double curvature = 0.0;         // d dot Q * d
    double step = trial;

    gpu.makeTrial(trial);
    trialLoss = gpu.findTrialLoss();
    curvature = 2.0 * (trialLoss - loss - slope * trial) / (trial * trial);

    if(isfinite(curvature) && curvature > 0.0){
        step = -slope / curvature;
    }

    return step;
}// end findExactStep

//****************************************************************************
// Purpose: Calculate beta of conjugate gradient (Lecture 3, page 48):
//              beta = (g dot Q * d) / (d dot Q * d)
//          where g is the new gradient and d is the old direction. A
//          quadratic function has gradient Q * x - b, so
//              Q * d = (g - old g) / step
//          The step is in the top and the bottom, so it cancels.
//
// Parameters: gpu          - holds both gradients and the old direction
//             gradientNorm - g dot g
//             oldSlope     - old g dot d, or 0 if there is no old direction
//
// Pre:  makeDirection was not called yet in this iteration.
//
// Post: Returns beta. Returns 0 (a gradient descent step) if there is no old
//       direction or if d dot Q * d is not positive.
//****************************************************************************
double findBeta(Gpu &gpu, double gradientNorm, double oldSlope){
    double beta = 0.0;
    double top = 0.0;
    double bottom = 0.0;

    if(oldSlope < 0.0){
        top = gradientNorm - gpu.findGradientOverlap();
        bottom = gpu.findDirectionSlope() - oldSlope;
        if(bottom > 0.0){
            beta = top / bottom;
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
//             oldSlope  - gradient dot direction of the last iteration, or 0
//                         in the first one. It is updated.
//             loss      - the loss, updated if a step is accepted
//
// Pre:  None
//
// Post: Returns true if a step was accepted.
//****************************************************************************
bool runGradientStep(Gpu &gpu, const Settings &settings, int method,
                     double &oldSlope, double &loss){
    double gradientNorm = gpu.findGradient();
    double beta = 0.0;
    double slope = 0.0;
    double step = settings.learningRate;
    bool isAccepted = false;

    checkNumber(gradientNorm, "Gradient");

    if(gradientNorm >= TINY){
        if(method == CONJUGATE_GRADIENT){
            beta = findBeta(gpu, gradientNorm, oldSlope);
        }
        gpu.makeDirection(beta);
        slope = gpu.findDirectionSlope();

        // The direction must go downhill. If not, use -gradient.
        if(slope >= 0.0){
            gpu.makeDirection(0.0);
            slope = -gradientNorm;
        }

        if(method == CONJUGATE_GRADIENT){
            step = findExactStep(gpu, slope, step, loss);
        }
        isAccepted = searchByHalves(gpu, settings, slope, step, loss);

        if(isAccepted){
            gpu.saveDirection();
            gpu.saveGradient();
            oldSlope = slope;
        }
    }

    return isAccepted;
}// end runGradientStep
