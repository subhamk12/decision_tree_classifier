#!/usr/bin/env python3
import sys
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from datetime import datetime

# Import DecisionTree helpers from parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from decision_tree import load_raw_data, encode_dataframe, split_features_labels


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_griddata(xs, ys, zs, Xi, Yi):

    Zi = griddata((xs, ys), zs, (Xi, Yi), method="cubic")
    if np.any(np.isnan(Zi)):
        Zi_linear = griddata((xs, ys), zs, (Xi, Yi), method="linear")
        Zi_nearest = griddata((xs, ys), zs, (Xi, Yi), method="nearest")
        # Fill nan positions first from linear then nearest
        mask = np.isnan(Zi)
        Zi[mask] = Zi_linear[mask]
        mask2 = np.isnan(Zi)
        Zi[mask2] = Zi_nearest[mask2]
    return Zi


def plot_3d_surface_and_save(
    df, x_col, y_col, z_col, out_path, best_row=None, title=None, cmap="viridis"
):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    xs = df[x_col].values.astype(float)
    ys = df[y_col].values.astype(float)
    zs = df[z_col].values.astype(float)

    xi = np.linspace(xs.min(), xs.max(), 80)
    yi = np.linspace(ys.min(), ys.max(), 80)
    Xi, Yi = np.meshgrid(xi, yi)

    Zi = safe_griddata(xs, ys, zs, Xi, Yi)

    # Surface
    surf = ax.plot_surface(
        Xi, Yi, Zi, cmap=cmap, alpha=0.85, linewidth=0, antialiased=True
    )

    # actual tested points
    ax.scatter(xs, ys, zs, color="k", s=40, label="tested points", depthshade=True)

    # annotate best
    if best_row is not None:
        bx = float(best_row[x_col])
        by = float(best_row[y_col])
        bz = float(best_row[z_col])
        ax.scatter([bx], [by], [bz], color="red", s=80, label="best (by val acc)")
        ax.text(bx, by, bz, f"  best\n  {bz:.4f}", color="red")

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_zlabel(z_col)
    ax.set_title(title if title is not None else f"{x_col} vs {y_col} vs {z_col}")
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=z_col)
    ax.view_init(elev=30, azim=-60)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def run(train_path, val_path, test_path, out_folder):
    os.makedirs(out_folder, exist_ok=True)

    log_path = os.path.join(out_folder, "part_f_log.txt")
    results_csv = os.path.join(out_folder, "part_f_grid_results.csv")
    report_txt = os.path.join(out_folder, "part_f_report.txt")
    preds_csv = os.path.join(out_folder, "part_f_best_test_predictions.csv")

    def log(msg):
        line = f"[{timestamp()}] {msg}"
        print(line)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log("Loading data...")
    train_df, val_df, test_df = load_raw_data(train_path, val_path, test_path)
    train_encoded, mappings = encode_dataframe(train_df)
    val_encoded, _ = encode_dataframe(val_df, mappings)
    test_encoded, _ = encode_dataframe(test_df, mappings)

    X_train, y_train = split_features_labels(train_encoded)
    X_val, y_val = split_features_labels(val_encoded)
    X_test, y_test = split_features_labels(test_encoded)

    param_grid = {
        "n_estimators": [50, 150, 250, 350],
        "max_features": [0.1, 0.3, 0.5, 0.7, 0.9],
        "min_samples_split": [2, 4, 6, 8, 10],
    }

    log("Beginning grid search...")
    results = []
    best = None
    best_val = -np.inf

    total = len(list(ParameterGrid(param_grid)))
    idx = 0
    for params in ParameterGrid(param_grid):
        idx += 1
        log(f"({idx}/{total}) Training with params: {params}")
        clf = RandomForestClassifier(
            criterion="entropy",
            n_estimators=params["n_estimators"],
            max_features=params["max_features"],
            min_samples_split=params["min_samples_split"],
            oob_score=True,
            n_jobs=-1,
            random_state=42,
        )
        clf.fit(X_train, y_train)

        # metrics
        train_acc = float(clf.score(X_train, y_train))
        val_acc = float(clf.score(X_val, y_val))
        test_acc = float(clf.score(X_test, y_test))
        oob = float(clf.oob_score_) if hasattr(clf, "oob_score_") else np.nan

        log(
            f" -> train: {train_acc:.6f}, val: {val_acc:.6f}, test: {test_acc:.6f}, oob: {oob:.6f}"
        )

        results.append(
            {
                "n_estimators": params["n_estimators"],
                "max_features": params["max_features"],
                "min_samples_split": params["min_samples_split"],
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "test_accuracy": test_acc,
                "oob_score": oob,
            }
        )

        # choose best by validation accuracy (tie-breaker: higher oob, then higher test)
        if val_acc > best_val or (
            np.isclose(val_acc, best_val) and (best is not None and oob > best[4])
        ):
            best_val = val_acc
            best = (params, clf, train_acc, val_acc, oob, test_acc)

    # Save full grid results
    df_results = pd.DataFrame(results)
    df_results.to_csv(results_csv, index=False)
    log(f"Saved full grid results to {results_csv}")

    if best is None:
        log("No best model found (this should not happen). Exiting.")
        return

    params, best_clf, best_train, best_val_acc, best_oob, best_test = best
    log(f"Best params (by validation): {params}")
    log(
        f"Best metrics -> train: {best_train:.6f}, val: {best_val_acc:.6f}, test: {best_test:.6f}, oob: {best_oob:.6f}"
    )

    # Save best model predictions on test set
    preds = best_clf.predict(X_test)
    pd.DataFrame({"result": preds}).to_csv(preds_csv, index=False)
    log(f"Saved best model test predictions to {preds_csv}")

    # Save a small report
    with open(report_txt, "w") as f:
        f.write(f"best_params: {params}\n")
        f.write(f"train_accuracy: {best_train:.6f}\n")
        f.write(f"val_accuracy: {best_val_acc:.6f}\n")
        f.write(f"test_accuracy: {best_test:.6f}\n")
        f.write(f"oob_score: {best_oob:.6f}\n")
    log(f"Saved report to {report_txt}")

    # --- Create & save 3D surfaces (use val_accuracy as z) ---
    # annotate best row for plots
    best_row = df_results.loc[
        (df_results["n_estimators"] == params["n_estimators"])
        & (df_results["max_features"] == params["max_features"])
        & (df_results["min_samples_split"] == params["min_samples_split"])
    ].reset_index(drop=True)
    if len(best_row) > 0:
        best_row = best_row.loc[0]
    else:
        best_row = None

    log("Creating 3D surface plots (validation accuracy)...")

    # plot: n_estimators vs max_features
    p1 = os.path.join(out_folder, "surf_n_estimators_vs_max_features_valacc.png")
    plot_3d_surface_and_save(
        df_results,
        x_col="n_estimators",
        y_col="max_features",
        z_col="val_accuracy",
        out_path=p1,
        best_row=best_row,
        title="n_estimators vs max_features vs val_accuracy",
    )
    log(f"Saved plot: {p1}")

    # plot: n_estimators vs min_samples_split
    p2 = os.path.join(out_folder, "surf_n_estimators_vs_min_samples_split_valacc.png")
    plot_3d_surface_and_save(
        df_results,
        x_col="n_estimators",
        y_col="min_samples_split",
        z_col="val_accuracy",
        out_path=p2,
        best_row=best_row,
        title="n_estimators vs min_samples_split vs val_accuracy",
    )
    log(f"Saved plot: {p2}")

    # plot: max_features vs min_samples_split
    p3 = os.path.join(out_folder, "surf_max_features_vs_min_samples_split_valacc.png")
    plot_3d_surface_and_save(
        df_results,
        x_col="max_features",
        y_col="min_samples_split",
        z_col="val_accuracy",
        out_path=p3,
        best_row=best_row,
        title="max_features vs min_samples_split vs val_accuracy",
    )
    log(f"Saved plot: {p3}")

    log("All done. Summary:")
    log(f" Best params: {params}")
    log(
        f" train: {best_train:.6f}, val: {best_val_acc:.6f}, test: {best_test:.6f}, oob: {best_oob:.6f}"
    )
    log(f" Files saved in folder: {out_folder}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print(
            "Usage: python part_f_rf.py <train.csv> <val.csv> <test.csv> <out_folder>"
        )
        sys.exit(1)
    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
