"""Convenience factory for scikit-learn Naive Bayes estimators."""
from sklearn.naive_bayes import (
    BernoulliNB,
    CategoricalNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)


def make_naive_bayes(kind="gaussian", alpha=1.0, **kwargs):
    """Return a configured sklearn model for the requested likelihood family.

    Kinds: gaussian, multinomial, bernoulli, categorical, complement.
    Inputs must follow that estimator's domain; see README for details.
    """
    kind = kind.lower()
    models = {
        "gaussian": lambda: GaussianNB(**kwargs),
        "multinomial": lambda: MultinomialNB(alpha=alpha, **kwargs),
        "bernoulli": lambda: BernoulliNB(alpha=alpha, **kwargs),
        "categorical": lambda: CategoricalNB(alpha=alpha, **kwargs),
        "complement": lambda: ComplementNB(alpha=alpha, **kwargs),
    }
    if kind not in models:
        raise ValueError(f"unknown Naive Bayes kind {kind!r}; choose from {', '.join(models)}")
    return models[kind]()

