# Python implementations

`linear_models.py` contains handwritten NumPy versions of a perceptron, online Adaline/LMS, and batch least-squares/ridge solvers. `library_api.py` demonstrates established scikit-learn estimators for comparison. `run_examples.py` generates the repository figures.

```bash
python -m pip install -r python/requirements.txt
python python/run_examples.py
```

The implementations use rows as observations. Standardization and model selection should be placed in a training-fold pipeline for real evaluation; the included synthetic examples only illustrate mechanics.
