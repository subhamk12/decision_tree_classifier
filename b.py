import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Import DecisionTree from parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from decision_tree import DecisionTree
from decision_tree import load_raw_data
from decision_tree import encode_dataframe
from decision_tree import split_features_labels
from decision_tree import evaluate_depths
from decision_tree import one_hot_encode

# global threshold for discrete vs continuous features
DISCRETE_THRESHOLD = 20


def run(train_path, val_path, test_path, out_folder):
    os.makedirs(out_folder, exist_ok=True)

    train_df, val_df, test_df = load_raw_data(train_path, val_path, test_path)

    train_encoded, mappings = encode_dataframe(train_df)
    val_encoded, _ = encode_dataframe(val_df, mappings)
    test_encoded, _ = encode_dataframe(test_df, mappings)

    X_train, y_train = split_features_labels(train_encoded)
    X_val, y_val = split_features_labels(val_encoded)
    X_test, y_test = split_features_labels(test_encoded)

    X_train_oh, mappings = one_hot_encode(X_train)
    X_val_oh, _ = one_hot_encode(X_val, mappings)
    X_test_oh, _ = one_hot_encode(X_test, mappings)

    depths = [15, 25, 35, 45]
    criteria = ["entropy"]

    for criterion in criteria:
        print(f"\n=== Running Decision Tree ({criterion}) ===")
        best_depth, train_accs, val_accs, test_accs = evaluate_depths(
            X_train_oh, y_train, X_val_oh, y_val, X_test_oh, y_test, depths, criterion
        )

        # Plot accuracy curves
        plt.figure()
        plt.plot(depths, train_accs, marker="o", label="Train")
        plt.plot(depths, val_accs, marker="o", label="Val")
        plt.plot(depths, test_accs, marker="o", label="Test")
        plt.xlabel("Max Depth")
        plt.ylabel("Accuracy")
        plt.title(f"Decision Tree ({criterion})")
        plt.legend()
        plt.tight_layout()
        plot_path = os.path.join(out_folder, f"part_b_{criterion}_depth_plot.png")
        plt.savefig(plot_path)
        plt.close()

        best_dt = DecisionTree(
            X_train_oh, y_train, max_depth=best_depth, criterion=criterion
        )
        best_dt.fit()
        preds = best_dt.predict(X_test_oh)

        out_path = os.path.join(
            out_folder, f"part_b_{criterion}_bestdepth_predictions.csv"
        )
        np.savetxt(
            out_path, preds, delimiter=",", fmt="%d", header="result", comments=""
        )

        print(f"[{criterion}] Best depth={best_depth}, saved predictions to {out_path}")
        print(f"[{criterion}] Plot saved to {plot_path}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python b.py <train.csv> <val.csv> <test.csv> <out_folder>")
        sys.exit(1)

    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
