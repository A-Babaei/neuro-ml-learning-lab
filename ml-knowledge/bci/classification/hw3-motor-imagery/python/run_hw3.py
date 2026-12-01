"""Leakage-aware teaching pipeline for BCI Competition IV Dataset 1b.

Epochs are extracted from cue markers, then independently filtered/referenced.
Scaling and CSP/FBCSP spatial filters are fit on training folds only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, welch
from scipy.integrate import trapezoid
from scipy.linalg import eigh
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BANDS = {"Delta": (0.5, 4.0), "Theta": (4.0, 8.0), "Alpha": (8.0, 12.0), "Beta": (12.0, 30.0)}


def _as_text(v):
    a = np.asarray(v)
    if a.dtype.kind in "US":
        return "".join(str(x) for x in a.ravel()).strip()
    if a.size == 1 and a.dtype == object:
        return _as_text(a.item())
    return "".join(chr(int(x)) for x in a.ravel() if int(x) != 0).strip()


def load_epochs(path: Path, duration=4.0, channels=None):
    d = loadmat(path, squeeze_me=True, struct_as_record=False)
    raw_counts = np.asarray(d["cnt"])
    raw = raw_counts.astype(float) * 0.1  # official 0.1 µV/count scale
    fs = float(np.asarray(d["nfo"].fs).squeeze())
    labels = [_as_text(x) for x in np.asarray(d["nfo"].clab, dtype=object).ravel()]
    positions = np.asarray(d["mrk"].pos, dtype=int).ravel() - 1  # MAT positions are 1-based
    y = np.asarray(d["mrk"].y, dtype=int).ravel()
    if raw.ndim != 2 or raw.shape[1] != len(labels):
        raise ValueError("Expected cnt as samples×channels and matching nfo.clab.")
    n = round(duration * fs)
    ch_names = channels or [x for x in ("C5", "C3", "C1", "Cz", "C2", "C4", "C6") if x in labels]
    if len(ch_names) < 2:
        raise ValueError("Could not find at least two requested sensorimotor channels.")
    idx = [labels.index(x) for x in ch_names]
    epochs, kept_y = [], []
    rejected = []
    for pos, label in zip(positions, y):
        if pos < 0 or pos + n > len(raw):
            rejected.append(int(pos + 1))
            continue
        epochs.append(raw[pos:pos+n, idx].T)
        kept_y.append(int(label))
    return np.asarray(epochs), np.asarray(kept_y), fs, ch_names, rejected, labels


def filter_and_car(epochs, fs, band=(0.5, 30.0)):
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, epochs, axis=-1)
    return filtered - filtered.mean(axis=1, keepdims=True)


def bandpower(epoch, fs, band):
    f, p = welch(epoch, fs=fs, nperseg=min(epoch.shape[-1], int(2*fs)), axis=-1)
    sel = (f >= band[0]) & (f <= band[1])
    return trapezoid(p[..., sel], f[sel], axis=-1)


def make_hand_features(epochs, fs):
    var = np.var(epochs, axis=-1, ddof=1)
    centered = epochs - epochs.mean(axis=-1, keepdims=True)
    moment2 = np.mean(centered**2, axis=-1)
    kurt = np.mean(centered**4, axis=-1) / np.maximum(moment2**2, np.finfo(float).tiny) - 3.0
    powers = {name: np.log(np.maximum(bandpower(epochs, fs, band), 1e-20)) for name, band in BANDS.items()}
    return {"Variance + kurtosis": np.concatenate([np.log(np.maximum(var,1e-20)), kurt], axis=1),
            "Band power": np.concatenate([powers[k] for k in BANDS], axis=1),
            "All hand-crafted": np.concatenate([np.log(np.maximum(var,1e-20)), kurt] + [powers[k] for k in BANDS], axis=1)}, powers


def fit_csp(X, y, n_pairs=2, reg=1e-3):
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("This CSP implementation supports exactly two classes.")
    covs = []
    for cls in classes:
        mats=[]
        for trial in X[y == cls]:
            trial = trial - trial.mean(axis=1, keepdims=True)
            cov = trial @ trial.T
            cov /= max(np.trace(cov), np.finfo(float).tiny)
            mats.append(cov)
        c = np.mean(mats, axis=0)
        c = (1-reg)*c + reg*np.trace(c)/len(c)*np.eye(len(c))
        covs.append(c)
    vals, vecs = eigh(covs[0], covs[0] + covs[1])
    order = np.argsort(vals)
    chosen = np.r_[order[:n_pairs], order[-n_pairs:]]
    return vecs[:, chosen]


def csp_features(X, filters):
    projected = np.einsum("cf,nct->nft", filters, X, optimize=True)
    variances = np.var(projected, axis=-1, ddof=1)
    variances /= np.maximum(variances.sum(axis=1, keepdims=True), np.finfo(float).tiny)
    return np.log(np.maximum(variances, 1e-20))


def make_model(kind):
    if kind == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance", metric="minkowski", p=2))


def cross_validate_features(X, y, kind, folds):
    oof = np.empty_like(y)
    scores = np.empty(len(y), dtype=float)
    fold_acc=[]
    for tr, te in folds:
        model = make_model(kind)
        model.fit(X[tr], y[tr])
        oof[te] = model.predict(X[te])
        if kind == "SVM":
            scores[te] = model.decision_function(X[te])
        else:
            classes = model[-1].classes_
            p = model.predict_proba(X[te])
            scores[te] = p[:, list(classes).index(1)]
        fold_acc.append(accuracy_score(y[te], oof[te]))
    return oof, scores, np.asarray(fold_acc)


def cross_validate_spatial(X, y, kind, folds, fs, n_pairs=2):
    # Filter banks remain separate. Every band filter and CSP transform is
    # calculated anew using only each fold's training trials.
    bank = {name: sosfiltfilt(butter(4, limits, btype="bandpass", fs=fs, output="sos"), X, axis=-1)
            for name, limits in BANDS.items()} if kind.startswith("FBCSP") else {"MuBeta": sosfiltfilt(butter(4, (8,30), btype="bandpass", fs=fs, output="sos"), X, axis=-1)}
    oof=np.empty_like(y); scores=np.empty(len(y)); fold_acc=[]
    for tr,te in folds:
        ftr=[]; fte=[]
        for _, band_X in bank.items():
            W=fit_csp(band_X[tr], y[tr], n_pairs=n_pairs)
            ftr.append(csp_features(band_X[tr], W)); fte.append(csp_features(band_X[te], W))
        Xtr=np.concatenate(ftr,axis=1); Xte=np.concatenate(fte,axis=1)
        model=make_model("SVM" if kind.endswith("SVM") else "KNN")
        model.fit(Xtr,y[tr]); oof[te]=model.predict(Xte)
        if kind.endswith("SVM"):
            scores[te]=model.decision_function(Xte)
        else:
            classes=model[-1].classes_; p=model.predict_proba(Xte)
            scores[te]=p[:,list(classes).index(1)]
        fold_acc.append(accuracy_score(y[te],oof[te]))
    return oof,scores,np.asarray(fold_acc)


def plot_results(output, epochs, filtered, labels, fs, channel_names, hand, outcomes):
    output.mkdir(parents=True, exist_ok=True)
    # Preprocessing example from the first epoch's central channel.
    fig,ax=plt.subplots(figsize=(11,4),constrained_layout=True)
    t=np.arange(epochs.shape[-1])/fs
    raw=epochs[0,channel_names.index("C3") if "C3" in channel_names else 0]
    proc=filtered[0,channel_names.index("C3") if "C3" in channel_names else 0]
    ax.plot(t,raw,lw=.8,label="Epoch with original reference")
    ax.plot(t,proc,lw=.9,label="0.5–30 Hz + CAR")
    ax.set(title=f"Trial example — {channel_names[channel_names.index('C3') if 'C3' in channel_names else 0]}",xlabel="Time after cue (s)",ylabel="Amplitude (µV)")
    ax.grid(alpha=.25);ax.legend(frameon=False);fig.savefig(output/"preprocessing_example.png",dpi=180);plt.close(fig)

    # Mean channel band power, log scale, per trial.
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for ax,(u,v,title) in zip(axs,[("Alpha","Beta","Alpha vs Beta"),("Delta","Theta","Delta vs Theta")]):
        for cls,color,name in [(1,"#2463eb","Class +1"),(-1,"#d24a43","Class −1")]:
            sel=labels==cls
            ax.scatter(hand[u][sel].mean(axis=1),hand[v][sel].mean(axis=1),s=26,alpha=.72,color=color,label=name,edgecolors="white",linewidths=.3)
        ax.set(title=title,xlabel=f"Mean log {u} power across channels",ylabel=f"Mean log {v} power across channels")
        ax.grid(alpha=.22);ax.legend(frameon=False)
    fig.savefig(output/"feature_spaces.png",dpi=180);plt.close(fig)

    names=list(outcomes)
    fig,ax=plt.subplots(figsize=(12,5),constrained_layout=True)
    means=[outcomes[n]["mean_accuracy"]*100 for n in names]
    stds=[outcomes[n]["std_accuracy"]*100 for n in names]
    ax.bar(np.arange(len(names)),means,yerr=stds,capsize=3,color=["#2b6cb0" if "SVM" in n else "#72a0c1" for n in names])
    ax.axhline(50,color="#555",ls="--",lw=1,label="50% reference")
    ax.set(xticks=np.arange(len(names)),xticklabels=names,ylabel="Accuracy (%)",title="Fixed 5-fold stratified CV — mean ± fold SD")
    plt.setp(ax.get_xticklabels(),rotation=25,ha="right");ax.grid(axis="y",alpha=.22);ax.legend(frameon=False)
    fig.savefig(output/"classifier_comparison.png",dpi=180);plt.close(fig)

    # Explicitly show one hand-crafted-feature SVM's held-out results.
    key="All hand-crafted + SVM"
    yhat=outcomes[key]["oof_predictions"].astype(int); score=outcomes[key]["oof_scores"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    cm=confusion_matrix(labels,yhat,labels=[-1,1])
    im=axs[0].imshow(cm,cmap="Blues")
    for i in range(2):
        for j in range(2): axs[0].text(j,i,str(cm[i,j]),ha="center",va="center",color="black",fontsize=12)
    axs[0].set(xticks=[0,1],xticklabels=["−1","+1"],yticks=[0,1],yticklabels=["−1","+1"],xlabel="Predicted label",ylabel="True label",title="Out-of-fold confusion matrix")
    fpr,tpr,_=roc_curve(labels,score,pos_label=1); auc=roc_auc_score(labels,score)
    axs[1].plot(fpr,tpr,color="#2b6cb0",label=f"SVM (AUC={auc:.3f})");axs[1].plot([0,1],[0,1],"--",color="#777",lw=1)
    axs[1].set(xlim=(0,1),ylim=(0,1),xlabel="False positive rate",ylabel="True positive rate",title="ROC from held-out decision scores")
    for ax in axs: ax.grid(alpha=.2)
    axs[1].legend(frameon=False)
    fig.savefig(output/"svm_confusion_roc.png",dpi=180);plt.close(fig)

    spatial=[n for n in names if n.startswith("CSP") or n.startswith("FBCSP")]
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    ax.bar(np.arange(len(spatial)),[outcomes[n]["mean_accuracy"]*100 for n in spatial],yerr=[outcomes[n]["std_accuracy"]*100 for n in spatial],capsize=3,color="#4a9b74")
    ax.axhline(50,color="#555",ls="--",lw=1)
    ax.set(xticks=np.arange(len(spatial)),xticklabels=spatial,ylabel="Accuracy (%)",title="CSP and FBCSP — out-of-fold results")
    plt.setp(ax.get_xticklabels(),rotation=20,ha="right");ax.grid(axis="y",alpha=.2)
    fig.savefig(output/"csp_fbcsp_comparison.png",dpi=180);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path(os.environ.get("BCI_DATASET","BCICIV_calib_ds1b_100Hz.mat")))
    ap.add_argument("--output",type=Path,default=Path("figures/generated"))
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--folds",type=int,default=5)
    args=ap.parse_args()
    epochs,y,fs,ch_names,rejected,all_labels=load_epochs(args.data)
    # Keep one consistent preprocessing signal for the statistical/power/CSP
    # comparisons. Epoch filtering is offline and zero phase.
    X=filter_and_car(epochs,fs)
    features,powers=make_hand_features(X,fs)
    splitter=StratifiedKFold(n_splits=args.folds,shuffle=True,random_state=args.seed)
    folds=list(splitter.split(np.zeros(len(y)),y))
    outcomes={}
    for feat_name,feat in features.items():
        for model_name in ("SVM","KNN"):
            pred,score,acc=cross_validate_features(feat,y,model_name,folds)
            name=f"{feat_name} + {model_name}"
            outcomes[name]={"mean_accuracy":float(acc.mean()),"std_accuracy":float(acc.std(ddof=1)),"fold_accuracy":acc.tolist(),"oof_predictions":pred,"oof_scores":score}
    for spatial_name in ("CSP + SVM","CSP + KNN","FBCSP + SVM","FBCSP + KNN"):
        pred,score,acc=cross_validate_spatial(X,y,spatial_name,folds,fs)
        outcomes[spatial_name]={"mean_accuracy":float(acc.mean()),"std_accuracy":float(acc.std(ddof=1)),"fold_accuracy":acc.tolist(),"oof_predictions":pred,"oof_scores":score}
    plot_results(args.output,epochs,X,y,fs,ch_names,powers,outcomes)
    serial={k:{kk:vv for kk,vv in v.items() if not isinstance(vv,np.ndarray)} for k,v in outcomes.items()}
    (args.output/"metrics.json").write_text(json.dumps({"dataset":"BCI Competition IV Dataset 1b","sampling_rate_hz":fs,"epoch_seconds":4.0,"epochs_used":len(y),"class_counts":{str(int(c)):int(np.sum(y==c)) for c in np.unique(y)},"channels":ch_names,"folds":args.folds,"seed":args.seed,"metrics":serial},indent=2),encoding="utf-8")
    key="All hand-crafted + SVM"
    lines=["fold_index,true_label,predicted_label,decision_score"]
    for i in range(len(y)):
        lines.append(f"{i},{int(y[i])},{int(outcomes[key]['oof_predictions'][i])},{float(outcomes[key]['oof_scores'][i]):.8g}")
    (args.output/"svm_oof_predictions.csv").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Epochs: {len(y)}; class counts: {dict((int(c),int((y==c).sum())) for c in np.unique(y))}; channels: {ch_names}")
    if rejected: print(f"Rejected out-of-range markers: {len(rejected)}")
    for n,v in outcomes.items(): print(f"{n}: {v['mean_accuracy']*100:.1f}% ± {v['std_accuracy']*100:.1f}% fold SD")
    print(f"Outputs: {args.output.resolve()}")


if __name__=="__main__":
    main()
