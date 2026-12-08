"""RentTheRunway · Phase 6: Model Selection (steps 28 to 30).

 28  Algorithm Selection     the eight algorithms and why each suits this task
 29  Model Initialization    each algorithm created with its starting hyperparameters
 30  Baseline Model          simple rules every real model has to beat

Output: reports/phase06_model_selection.md, work/selection.pkl
Run: backend/.venv/Scripts/python.exe -I ml/pipelines/size_fit_renttherunway/phase06_model_selection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from pipelines.common import store  # noqa: E402

store.setup()
import numpy as np  # noqa: E402

import models  # noqa: E402
from common.np_ml import LABELS  # noqa: E402
from pipelines.common import metrics  # noqa: E402
from pipelines.common.report import PhaseReport  # noqa: E402

WHY = {
    "Linear Regression": ("linear", "the simplest learned model; shows what a straight-line fit can do", "yes"),
    "Logistic Regression": ("linear", "the standard probabilistic classifier; weights are readable", "yes"),
    "Gradient Descent": ("linear (optimiser)", "same model as Logistic Regression but trained with full-batch "
                         "gradient descent, to show the optimisation itself", "yes"),
    "SVM": ("linear, margin-based", "maximises the margin between classes; robust with many one-hot columns", "yes"),
    "KNN": ("instance-based", "'people with bodies like yours found this size...': matches the problem's intuition", "yes"),
    "Decision Tree": ("tree", "learns thresholds and interactions on its own; easy to explain", "no"),
    "Random Forest": ("tree ensemble", "averages many trees to cut the variance of a single tree", "no"),
    "Gradient Boosting": ("tree ensemble", "usually the strongest on tabular data; corrects its own mistakes", "no"),
}


def main() -> None:
    d = store.load(HERE, "split")
    rep = PhaseReport(HERE, 6, "RentTheRunway clothing fit", "phase06_model_selection.py")

    rep.step(28)
    rep.text("The task is supervised **multi-class classification** on tabular data (70 numeric columns after "
             "encoding, 125k training rows, imbalanced classes). The eight algorithms from the course are all "
             "applicable; they cover linear, distance-based and tree-based families, so the comparison shows which "
             "kind of model suits the problem.")
    rep.table(["Algorithm", "Family", "Why it suits this task", "Needs scaled inputs"],
              [(n, *WHY[n]) for n in models.ALGORITHMS])
    rep.text("Pandas, scikit-learn and XGBoost cannot run on this machine (Windows Application Control), so every "
             "algorithm is implemented from scratch in NumPy (`ml/common/np_ml.py`, `models.py`). The Gradient "
             "Boosting implementation follows the XGBoost idea: shallow trees fitted to the gradient of the loss, "
             "with histogram binning.")

    rep.step(29)
    init = {}
    for name, (hp, desc) in models.ALGORITHMS.items():
        models.build(name, **hp)  # instantiate to check the configuration is valid
        init[name] = hp
    rep.table(["Algorithm", "Implementation", "Starting hyperparameters"],
              [(n, models.ALGORITHMS[n][1], ", ".join(f"{k}={v}" for k, v in hp.items())) for n, hp in init.items()])
    rep.text("Starting values are standard defaults scaled to the data size (e.g. a minimum leaf size of a few "
             "hundred rows for 125k training rows). Phase 9 searches around them.")

    rep.step(30)
    ytr, yva = d["ytr"], d["yva"]
    majority = int(np.bincount(ytr, minlength=3).argmax())
    prior = np.bincount(ytr, minlength=3) / len(ytr)
    rng = np.random.default_rng(42)
    baselines = {
        "Always 'fit' (majority class)": np.full(len(yva), majority),
        "Random guess in training proportions": rng.choice(3, size=len(yva), p=prior),
    }
    proba = {"Always 'fit' (majority class)": np.tile(np.eye(3)[majority], (len(yva), 1)),
             "Random guess in training proportions": np.tile(prior, (len(yva), 1))}
    rows, res = [], {}
    for name, pred in baselines.items():
        m = metrics.classification(yva, pred, proba[name], LABELS)
        res[name] = m
        rows.append((name, m["accuracy"], m["f1_macro"], m["recall_macro"], m["roc_auc"]))
    rep.table(["Baseline (validation set)", "Accuracy", "Macro F1", "Balanced accuracy", "ROC-AUC"], rows)
    best = max(res, key=lambda k: res[k]["f1_macro"])
    rep.text(f"The majority baseline shows why accuracy is the wrong yardstick here: it is "
             f"{100 * res['Always ' + chr(39) + 'fit' + chr(39) + ' (majority class)']['accuracy']:.0f}% accurate while "
             f"never predicting 'small' or 'large'. The bar a real model has to clear is the best baseline macro F1, "
             f"**{res[best]['f1_macro']:.3f}** ({best.lower()}), and a ROC-AUC above 0.5.")
    store.save(HERE, "selection", {"init": init, "baselines": res})
    rep.save("phase06_model_selection.md")


if __name__ == "__main__":
    main()
