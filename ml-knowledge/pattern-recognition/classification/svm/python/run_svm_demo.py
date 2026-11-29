"""Compare scikit-learn RBF SVM and a from-scratch linear SVM."""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from svm_library import fit_svm
from linear_svm_from_scratch import linear_svm_from_scratch, predict

X, y01 = make_moons(n_samples=400, noise=0.22, random_state=7)
y = np.where(y01 == 0, -1.0, 1.0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
    stratify=y, random_state=17)
rbf = fit_svm(Xtr, ytr, kernel="rbf", C=2.0, gamma="scale").fit(Xtr, ytr)
linear = linear_svm_from_scratch(Xtr, ytr, C=1.0, epochs=4000)
print("RBF SVC accuracy:", accuracy_score(yte, rbf.predict(Xte)))
print("From-scratch linear accuracy:", accuracy_score(yte, predict(linear, Xte)))
print("RBF SVC report:\n", classification_report(yte, rbf.predict(Xte)))
