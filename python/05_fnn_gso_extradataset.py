"""Preprocessing of the extra datasets (Seoul Bike Sharing Demand & Students Dropout) and benchmark on all datasets."""
import csv
import importlib.util
import os
import sys
import time
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from course_core import (
    Config,
    examples,
    prepare_data,
    init_fnn,
    train_fnn,
    train_meta_fnn,
    train_mlp,
    train_random_nn,
    predict,
)
from optimizers import (
    optimizer_gso,
    optimizer_gsodbo,
    optimizer_lgso,
    optimizer_ga,
    optimizer_pso,
)


def _load_base_benchmark():
    """Load the metric and baseline helper functions from 04_fnn_gso.py."""
    path = os.path.join(CURRENT_DIR, "04_fnn_gso.py")
    spec = importlib.util.spec_from_file_location("fnn_gso_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def preprocess_seoul_bike(raw_csv_path, out_csv_path, max_rows=None):
    """Convert the Seoul Bike Sharing Demand CSV into a numeric format with no missing values."""
    # UCI files sometimes require latin1/cp1252 encoding
    try:
        df = pd.read_csv(raw_csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(raw_csv_path, encoding="cp1252")

    df.columns = [c.strip() for c in df.columns]

    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    target_col = next((c for c in df.columns if "rented bike" in c.lower()), None)
    if target_col is None:
        raise ValueError(f"Hedef sütun bulunamadı. Sütunlar: {list(df.columns)}")

    if date_col is not None:
        dt = pd.to_datetime(df[date_col], dayfirst=True, errors="coerce")
        df["month"] = dt.dt.month.fillna(0).astype(float)
        df["day_of_week"] = dt.dt.dayofweek.fillna(0).astype(float)
        df = df.drop(columns=[date_col])

    # Convert categorical columns to numeric codes safely
    for col in df.columns:
        if col == target_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.Categorical(df[col].astype(str).str.strip()).codes.astype(float)

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    # Optional subsampling (keeps the multi-seed runtime under control)
    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[:max_rows].reset_index(drop=True)

    # Move the target to the last column
    feature_cols = [c for c in df.columns if c != target_col]
    ordered = df[feature_cols + [target_col]].astype(float)

    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    ordered.to_csv(out_csv_path, index=False)

    return {
        "name": "seoul_bike_extra",
        "task": "regression",
        "path": out_csv_path,
        "features": list(range(len(feature_cols))),
        "target": len(feature_cols),
        "categorical": (),
        "split_file": None,
    }


def preprocess_students_dropout(raw_csv_path, out_csv_path):
    """Convert the Students Dropout CSV (comma or semicolon separated) into a numeric format."""
    # The UCI file usually uses ';' as the delimiter
    with open(raw_csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
        first_line = f.readline()
    sep = ";" if first_line.count(";") > first_line.count(",") else ","

    df = pd.read_csv(raw_csv_path, sep=sep)
    df.columns = [c.strip() for c in df.columns]

    target_col = next((c for c in df.columns if c.lower() == "target"), df.columns[-1])
    label_map = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}

    if not pd.api.types.is_numeric_dtype(df[target_col]):
        y_num = df[target_col].astype(str).str.strip().map(label_map)
        if y_num.isna().any():
            y_num = pd.Categorical(df[target_col].astype(str).str.strip()).codes
        df[target_col] = y_num

    for col in df.columns:
        if col == target_col:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.Categorical(df[col].astype(str).str.strip()).codes.astype(float)

    df = df.dropna().reset_index(drop=True)
    feature_cols = [c for c in df.columns if c != target_col]
    ordered = df[feature_cols + [target_col]]

    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    ordered.to_csv(out_csv_path, index=False)

    return {
        "name": "students_dropout_extra",
        "task": "classification",
        "path": out_csv_path,
        "features": list(range(len(feature_cols))),
        "target": len(feature_cols),
        "categorical": (),
        "split_file": None,
    }


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(
    seoul_csv="data/SeoulBikeData.csv",
    dropout_csv="data/academicsuccess.csv",
    seoul_max_rows=2000,
    run_multi_seed=False,
):
    base = _load_base_benchmark()
    out_dir = "results_gso_extra"
    proc_dir = os.path.join(out_dir, "processed")
    os.makedirs(out_dir, exist_ok=True)

    # The six core datasets of the repository (with their saved fixed splits)
    datasets = list(examples())
    if os.path.exists(seoul_csv):
        datasets.append(
            preprocess_seoul_bike(
                seoul_csv,
                os.path.join(proc_dir, "seoul_bike_processed.csv"),
                max_rows=seoul_max_rows,
            )
        )
    else:
        print(f"[Uyarı] Dosya bulunamadı, atlandı: {seoul_csv}")

    if os.path.exists(dropout_csv):
        datasets.append(
            preprocess_students_dropout(
                dropout_csv,
                os.path.join(proc_dir, "students_dropout_processed.csv"),
            )
        )
    else:
        print(f"[Uyarı] Dosya bulunamadı, atlandı: {dropout_csv}")

    # Config() holds a single seed; repeated experiments need the "repeated" profile (11-20)
    cfg = Config.for_profile("repeated") if run_multi_seed else Config()
    seeds = list(cfg.seeds)
    primary_seed = seeds[0]
    summary_rows = []

    for seed in seeds:
        for ex in datasets:
            print(f"\n=== {ex['name']} ({ex['task']}) | Seed: {seed} ===")
            data = prepare_data(
                path=ex["path"],
                features=ex["features"],
                target=ex["target"],
                categorical=ex["categorical"],
                task=ex["task"],
                split_file=ex["split_file"],
                seed=seed,
            )
            Xtr, ytr = data["Xtrain"], data["ytrain"]
            Xval, yval = data["Xval"], data["yval"]
            Xte, yte = data["Xtest"], data["ytest"]
            histories = {}

            def _record(model_name, raw_pred, elapsed, evals=""):
                pred = raw_pred * data["ystd"] + data["ymean"]
                row = dict(
                    dataset=ex["name"],
                    task=ex["task"],
                    seed=seed,
                    model=model_name,
                    mae="",
                    rmse="",
                    r2="",
                    accuracy="",
                    macro_precision="",
                    macro_recall="",
                    macro_f1="",
                    evals=evals,
                    time_sec=round(elapsed, 4),
                )
                if ex["task"] == "classification":
                    m = base.classification_metrics_full(yte, pred, data["classes"])
                    row.update(
                        accuracy=round(float(m.get("accuracy", np.nan)), 4),
                        macro_precision=round(float(m["macro_precision"]), 4),
                        macro_recall=round(float(m["macro_recall"]), 4),
                        macro_f1=round(float(m.get("macro_f1", np.nan)), 4),
                    )
                    print(
                        f"  {model_name:10s} | Acc={row['accuracy']:.4f} "
                        f"| MacroP={row['macro_precision']:.4f} "
                        f"| MacroR={row['macro_recall']:.4f} "
                        f"| MacroF1={row['macro_f1']:.4f} | Time={elapsed:.2f}s"
                    )
                    if model_name in ("FNN-GSO", "FNN-GSODBO", "FNN-LGSO") and seed == primary_seed:
                        base.plot_confusion_matrix(
                            m["confusion_matrix_verified"],
                            data["classes"],
                            model_name,
                            ex["name"],
                            seed,
                            out_dir,
                        )
                else:
                    m = base.regression_metrics_full(yte, pred)
                    row.update(
                        mae=round(float(m["mae"]), 4),
                        rmse=round(float(m["rmse"]), 4),
                        r2=round(float(m["r2"]), 4),
                    )
                    print(
                        f"  {model_name:10s} | MAE={row['mae']:.4f} "
                        f"| RMSE={row['rmse']:.4f} | R2={row['r2']:.4f} | Time={elapsed:.2f}s"
                    )
                summary_rows.append(row)

            t0 = time.perf_counter()
            _record("Ridge", base.fit_predict_ridge(Xtr, ytr, Xval, yval, Xte), time.perf_counter() - t0)

            t0 = time.perf_counter()
            _record("kNN", base.fit_predict_knn(Xtr, ytr, Xval, yval, Xte), time.perf_counter() - t0)

            t0 = time.perf_counter()
            m_mlp = base._extract_model(train_mlp(Xtr, ytr, Xval, yval, cfg, seed))
            _record("MLP", predict(m_mlp, Xte), time.perf_counter() - t0)

            t0 = time.perf_counter()
            m_elm = base._extract_model(train_random_nn(Xtr, ytr, cfg, seed, direct=False))
            _record("ELM", predict(m_elm, Xte), time.perf_counter() - t0)

            t0 = time.perf_counter()
            m_rvfl = base._extract_model(train_random_nn(Xtr, ytr, cfg, seed, direct=True))
            _record("RVFL", predict(m_rvfl, Xte), time.perf_counter() - t0)

            init_base = init_fnn(Xtr, cfg.rules, 1, seed)
            t0 = time.perf_counter()
            m_anfis = base._extract_model(train_fnn(init_base, Xtr, ytr, Xval, yval, cfg))
            _record("ANFIS", predict(m_anfis, Xte), time.perf_counter() - t0)

            for name, opt_fn in [
                ("FNN-GSO", optimizer_gso),
                ("FNN-GSODBO", optimizer_gsodbo),
                ("FNN-LGSO", optimizer_lgso),
                ("FNN-GA", optimizer_ga),
                ("FNN-PSO", optimizer_pso),
            ]:
                initial = init_fnn(Xtr, cfg.rules, 1, seed)
                t0 = time.perf_counter()
                model, search = train_meta_fnn(initial, Xtr, ytr, Xval, yval, cfg, seed, opt_fn)
                elapsed = time.perf_counter() - t0
                histories[name] = search["history"]
                _record(name, predict(model, Xte), elapsed, evals=search["evals"])

            if seed == primary_seed:
                base.plot_convergence(histories, ex["name"], seed, out_dir)

    raw_csv = os.path.join(out_dir, "extra_results_raw.csv")
    _write_csv(raw_csv, summary_rows)

    metric_cols = ["mae", "rmse", "r2", "accuracy", "macro_precision", "macro_recall", "macro_f1", "time_sec"]
    grouped = {}
    for r in summary_rows:
        key = (r["dataset"], r["task"], r["model"])
        grouped.setdefault(key, {c: [] for c in metric_cols})
        for c in metric_cols:
            if r[c] != "":
                grouped[key][c].append(float(r[c]))

    agg_rows = []
    for (dataset, task, model), vals in grouped.items():
        agg = dict(dataset=dataset, task=task, model=model, n_seeds=len(seeds))
        for c in metric_cols:
            arr = np.asarray(vals[c], dtype=float)
            agg[f"{c}_mean"] = round(float(np.mean(arr)), 4) if len(arr) else ""
            agg[f"{c}_std"] = round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else (0.0 if len(arr) == 1 else "")
        agg_rows.append(agg)

    agg_csv = os.path.join(out_dir, "extra_results_mean_std.csv")
    _write_csv(agg_csv, agg_rows)
    print(f"\nKaydedildi: {raw_csv}\nKaydedildi: {agg_csv}")


if __name__ == "__main__":
    main(run_multi_seed=True)
