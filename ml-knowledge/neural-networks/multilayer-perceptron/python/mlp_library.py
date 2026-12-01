"""scikit-learn MLPRegressor convenience constructor."""
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_mlp_regressor(hidden_sizes=(20,), random_state=7, alpha=1e-4,
                        max_iter=3000):
    """Return feature-scaling + built-in MLP regression pipeline."""
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=tuple(hidden_sizes), activation="tanh",
                     solver="lbfgs", alpha=alpha, max_iter=max_iter,
                     random_state=random_state, tol=1e-8),
    )
