"""
FNN-GSO, FNN-GSODBO, and FNN-LGSO Comparison Script
====================================================
This script tests the integration of the Glider Snake Optimizer (GSO)
and its variants (GSODBO and LGSO) into a Fuzzy Neural Network (TSK-1 FNN) architecture
as part of the Hybrid Intelligent Systems course and compares them with the basic models specified in the course syllabus.

Data sets used (initial integration)
- Regression : Energy Efficiency (energy_heating) -> MAE, RMSE, R^2
- Classification : Seeds (seeds) -> Accuracy, macro Precision, macro Recall, macro F1, and Confusion Matrix

Models Compared:
1. Basic Models : Ridge, kNN
2. Standalone Neural Networks : MLP, ELM, RVFL
3. Gradient-Based FNN : ANFIS (same architecture trained without heuristics)
4. Heuristic FNN Models : FNN-GSO, FNN-GSODBO, FNN-LGSO, FNN-GA, FNN-PSO
"""

import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt

# Core Functions and Optimization Algorithms in the Course Repository
from course_core import (
    Config, examples, prepare_data, init_fnn,
    train_mlp, train_random_nn, train_fnn, train_meta_fnn,
    ridge_solve, predict, classification_metrics, rmse
)
from optimizers import (
    optimizer_gso, optimizer_gsodbo, optimizer_lgso,
    optimizer_ga, optimizer_pso
)


def _extract_model(res):
    return res[0] if isinstance(res, tuple) else res


def regression_metrics_full(y_true, y_pred):
    """Calculates all metrics required in the course guidelines for regression problems on the original target scale: MAE, RMSE, and R^2."""
  
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    err = y_true - y_pred

    mae = float(np.mean(np.abs(err)))                  # Mean Absolute Error
    rmse_val = float(rmse(y_pred, y_true))             # Root Mean Square Error
    ss_res = float(np.sum(err ** 2))                   # Sum of the squares
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))  # Total variance
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")  # Coefficient of determination

    return dict(mae=mae, rmse=rmse_val, r2=r2)


def classification_metrics_full(y_true, pred_scores, classes):
    """
    For classification problems, in addition to the predefined metrics in the repository (Accuracy, macro F1), it calculates macro Precision, macro Recall, 
    and the validated confusion matrix, as required by the guidelines.
    """
  
    # 1) Retrieve the existing classification metrics from the repository
    base = classification_metrics(y_true, pred_scores, classes)

    # 2) Select the class with the highest score (argmax) as the predicted label
    y_true_arr = np.asarray(y_true).ravel()
    classes_arr = np.asarray(classes)
    pred_idx = np.argmax(pred_scores, axis=1)
    y_pred_arr = classes_arr[pred_idx]

    # 3) Create the confusion matrix (rows: actual class, columns: predicted class)
    k = len(classes_arr)
    cm = np.zeros((k, k), dtype=int)
    for idx_t, ct in enumerate(classes_arr):
        for idx_p, cp in enumerate(classes_arr):
            cm[idx_t, idx_p] = int(np.sum((y_true_arr == ct) & (y_pred_arr == cp)))

    # 4) Calculate Precision and Recall for each class using the TP, FP, and FN values
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp

    # Determine class-based precision and sensitivity by preventing division-by-zero errors
    precision_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall_c = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)

    # 5) Add class averages (macro) to the dictionary
    base['macro_precision'] = float(np.mean(precision_c))
    base['macro_recall'] = float(np.mean(recall_c))
    base['confusion_matrix_verified'] = cm
    return base


def fit_predict_ridge(Xtr, ytr, Xval, yval, Xte, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    """
   Base Model 1: Ridge (linear model with L2 regularization).
    - A constant term (bias) column is added.
    - The optimal regularization coefficient (lambda) is selected using only the validation data.
    - The test data is used only during the final prediction step.
    """
    Atr = np.c_[np.ones((len(Xtr), 1)), Xtr]
    Aval = np.c_[np.ones((len(Xval), 1)), Xval]
    Ate = np.c_[np.ones((len(Xte), 1)), Xte]

    best_err, best_w = float('inf'), None
    for lam in lams:
        w = ridge_solve(Atr, ytr, lam)
        err = rmse(Aval @ w, yval)
        if err < best_err:
            best_err, best_w = err, w
    return Ate @ best_w


def fit_predict_knn(Xtr, ytr, Xval, yval, Xte, ks=(3, 5, 7, 9)):
    """
    Base Model 2: k-Nearest Neighbors (kNN).
    - Calculates the average of the k nearest training examples using Euclidean distance.
    - The optimal number of k neighbors is selected using only the validation data (Xval, yval).
    """
  
    def _pred(X_eval, k):
        dists = np.sqrt(np.maximum(0.0, np.sum((X_eval[:, None, :] - Xtr[None, :, :]) ** 2, axis=2)))
        idx = np.argpartition(dists, k, axis=1)[:, :k]
        return np.mean(ytr[idx], axis=1)

    best_k, best_err = ks[0], float('inf')
    for k in ks:
        if k >= len(Xtr):
            continue
        err = rmse(_pred(Xval, k), yval)
        if err < best_err:
            best_err, best_k = err, k
    return _pred(Xte, best_k)


def plot_convergence(histories, dataset_name, out_dir):
    plt.figure(figsize=(7, 4.5))
    for label, hist in histories.items():
        evals = np.arange(1, len(hist) + 1)
        plt.plot(evals, hist, linewidth=2, label=label)
    plt.xlabel('Function Evaluations (FEs)')
    plt.ylabel('Best Validation RMSE')
    plt.title(f'Convergence Curve — {dataset_name}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f'convergence_{dataset_name}.png')
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f'  -> Plot saved: {out_path}')


def plot_confusion_matrix(cm, classes, model_name, dataset_name, out_dir):
    cm = np.asarray(cm)
    labels = [str(c) for c in classes]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap='Blues')
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(f'Confusion Matrix — {model_name} ({dataset_name})')

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha='center', va='center',
                color='white' if cm[i, j] > thresh else 'black'
            )

    fig.tight_layout()
    safe_model = model_name.lower().replace('-', '_')
    out_path = os.path.join(out_dir, f'cm_{safe_model}_{dataset_name}.png')
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'  -> Confusion matrix plot saved: {out_path}')

def main():
    # Create an output folder for results tables and convergence plots
    out_dir = 'results_gso'
    os.makedirs(out_dir, exist_ok=True)

    # Load the default course configuration (number of rules, budget=320 FEs, seeds)
    cfg = Config()

    # 1 regression + 1 classification dataset selected for the first model integration
    target_names = {'energy_heating', 'seeds'}
    selected_datasets = [ex for ex in examples() if ex['name'] in target_names]

    # A fixed initial seed for reproducibility
    seed = cfg.seeds[0]
    summary_rows = []

    for ex in selected_datasets:
        print(f"\n================ Veri Seti: {ex['name']} ({ex['task']}) | Seed: {seed} ================")

       # Load fixed data splitting; scaling is learned solely from the training data
        data = prepare_data(**{k: v for k, v in ex.items() if k != 'name'})
        Xtr, ytr = data['Xtrain'], data['ytrain']
        Xval, yval = data['Xval'], data['yval']
        Xte, yte = data['Xtest'], data['ytest']
        histories = {}

        def _record(model_name, raw_pred, elapsed, evals=''):
            """Model tahminlerini orijinal ölçeğe çevirir, metrikleri yazar ve CSV listesine ekler."""
            pred = raw_pred * data['ystd'] + data['ymean']
            row = dict(
                dataset=ex['name'], task=ex['task'], seed=seed, model=model_name,
                mae='', rmse='', r2='', accuracy='', macro_precision='',
                macro_recall='', macro_f1='', evals=evals, time_sec=round(elapsed, 4)
            )
            if ex['task'] == 'classification':
                m = classification_metrics_full(yte, pred, data['classes'])
                row.update(
                    accuracy=round(m.get('accuracy', np.nan), 4),
                    macro_precision=round(m['macro_precision'], 4),
                    macro_recall=round(m['macro_recall'], 4),
                    macro_f1=round(m.get('macro_f1', np.nan), 4),
                )
                print(
                    f"  {model_name:9s} | Acc={row['accuracy']:.4f} "
                    f"| MacroP={row['macro_precision']:.4f} "
                    f"| MacroR={row['macro_recall']:.4f} "
                    f"| MacroF1={row['macro_f1']:.4f} "
                    f"| Süre={elapsed:.2f}s"
                )
                if model_name in ('FNN-GSO', 'FNN-GSODBO', 'FNN-LGSO'):
                  plot_confusion_matrix( m['confusion_matrix_verified'],data['classes'],model_name, ex['name'],out_dir,)
                    
            else:
                m = regression_metrics_full(yte, pred)
                row.update(
                    mae=round(m['mae'], 4),
                    rmse=round(m['rmse'], 4),
                    r2=round(m['r2'], 4),
                )
                print(
                    f"  {model_name:9s} | MAE={row['mae']:.4f} "
                    f"| RMSE={row['rmse']:.4f} "
                    f"| R2={row['r2']:.4f} "
                    f"| Süre={elapsed:.2f}s"
                )
            summary_rows.append(row)

        # --- 1) Basic Models (Ridge and kNN) ---
        t0 = time.perf_counter()
        _record('Ridge', fit_predict_ridge(Xtr, ytr, Xval, yval, Xte), time.perf_counter() - t0)

        t0 = time.perf_counter()
        _record('kNN', fit_predict_knn(Xtr, ytr, Xval, yval, Xte), time.perf_counter() - t0)

        # --- 2) Single-Layer Neural Networks (MLP, ELM, RVFL) ---
        t0 = time.perf_counter()
        m_mlp = _extract_model(train_mlp(Xtr, ytr, Xval, yval, cfg, seed))
        _record('MLP', predict(m_mlp, Xte), time.perf_counter() - t0)

        t0 = time.perf_counter()
        m_elm = _extract_model(train_random_nn(Xtr, ytr, cfg, seed, direct=False))
        _record('ELM', predict(m_elm, Xte), time.perf_counter() - t0)

        t0 = time.perf_counter()
        m_rvfl = _extract_model(train_random_nn(Xtr, ytr, cfg, seed, direct=True))
        _record('RVFL', predict(m_rvfl, Xte), time.perf_counter() - t0)

        # --- 3) The Same FNN Architecture Trained Without Heuristics (ANFIS - Gradient-Based) ---
        init_base = init_fnn(Xtr, cfg.rules, 1, seed)
        t0 = time.perf_counter()
        m_anfis = _extract_model(train_fnn(init_base, Xtr, ytr, Xval, yval, cfg))
        _record('ANFIS', predict(m_anfis, Xte), time.perf_counter() - t0)

        # --- 4) FNN Models with Heuristic Optimization ---
        # All heuristic methods start with the same initial FNN architecture and the same budget of 320 FEs
        for name, opt_fn in [
            ('FNN-GSO', optimizer_gso),
            ('FNN-GSODBO', optimizer_gsodbo),
            ('FNN-LGSO', optimizer_lgso),
            ('FNN-GA', optimizer_ga),
            ('FNN-PSO', optimizer_pso),
        ]:
            initial = init_fnn(Xtr, cfg.rules, 1, seed)
            t0 = time.perf_counter()
            model, search = train_meta_fnn(initial, Xtr, ytr, Xval, yval, cfg, seed, opt_fn)
            elapsed = time.perf_counter() - t0
            histories[name] = search['history']
            _record(name, predict(model, Xte), elapsed, evals=search['evals'])

        # Save the convergence graph for iterative methods
        plot_convergence(histories, ex['name'], out_dir)

    # Write to CSV to use the numerical results of all models in reporting
    csv_path = os.path.join(out_dir, 'summary_results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f'\nTüm özet sonuçlar kaydedildi: {csv_path}')


if __name__ == '__main__':
    main()
