# Linear Networks: Perceptron, Adaline/LMS, and Least Squares

This module covers single-layer models whose prediction is based on an affine score. It distinguishes a thresholded classifier from a linear unit trained to minimize a continuous-valued loss, and connects online learning with batch least squares.

## Contents

- [Mathematical formulation](mathematics.md): affine neuron, perceptron update/convergence, LMS, least squares, ridge, and Gaussian MAP connection.
- [Methods and comparison](methods.md): assumptions, use cases, limitations, and choice guide.
- [Python examples](python/): handwritten implementations and scikit-learn API counterparts.
- [MATLAB examples](matlab/): from-scratch routines and toolbox counterparts.
- [Figures](figures/): generated separable classification and regression convergence plots.
- [Source map](SOURCE_MAP.md): links the module to the supplied Haykin 2009 book; no textbook files are redistributed.

## Learning sequence

1. Learn the affine neuron $z=w^\mathsf{T}x+b$ and bias augmentation.
2. Train a perceptron for labels $y\in\{-1,+1\}$; its update is driven by classification mistakes.
3. Train Adaline/LMS on continuous targets by minimizing squared error; predictions may be thresholded afterward for classification.
4. Compare iterative LMS with the batch least-squares solution.
5. Add ridge regularization and interpret it as a Gaussian-prior MAP estimator under stated assumptions.

## Quick start

```bash
python -m pip install -r python/requirements.txt
python python/run_examples.py
```

MATLAB routines are in `matlab/`; from-scratch examples need base MATLAB. The library comparison uses `fitclinear` and `fitrlinear` from Statistics and Machine Learning Toolbox.

## Key distinctions

| Model / rule | Prediction | Training objective | Can fit nonlinear boundary? |
|---|---|---|---|
| Perceptron | sign of affine score | mistake-driven update | No |
| Adaline / LMS | affine real-valued score | squared error | No |
| Least squares | affine real-valued score | global squared-error minimum | No |
| Ridge regression | affine real-valued score | squared error + L2 penalty | No |

Feature maps can make a linear model nonlinear with respect to the original input, but the decision function remains linear in the chosen feature representation.

## Interpretation and limitations

- Perceptron convergence requires linearly separable training examples and standard update assumptions; noisy/nonseparable data need not converge to zero mistakes.
- LMS/Adaline minimizes squared error, not classification error. Thresholding an LMS score does not make its training objective a classification loss.
- Least squares is sensitive to outliers and can be ill-conditioned; ridge stabilizes the estimate but introduces bias.
- Standardization, feature selection, and regularization strength must be fit/selected within training data during cross-validation.
- The example figures use synthetic data for method illustration, not evidence about real-world performance.

## Generated examples

![Perceptron decision boundary and mistakes by epoch](figures/perceptron_separable.png)

![LMS convergence and batch/ridge fits](figures/lms_least_squares.png)

## Reference

Haykin, S. (2009). *Neural Networks and Learning Machines*, 3rd ed., Chapters 1–3: perceptron; regression/MAP model building; least-mean-square learning. The 2006 supplied PDF’s contents were not extractable, so no chapter-specific claim is attributed to it here.
