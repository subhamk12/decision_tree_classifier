import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import DecisionTree from parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from decision_tree import DecisionTree
from decision_tree import load_raw_data
from decision_tree import encode_dataframe
from decision_tree import split_features_labels
from decision_tree import one_hot_encode
from decision_tree import evaluate_depths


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
    best_depth, best_val_acc = None, -1

    for d in depths:
        train_accs, val_accs, test_accs = [], [], []
        clf = DecisionTree(X_train_oh, y_train, max_depth=d, criterion="entropy")
        clf.fit()
        num_nodes_list, train_acc_list, val_acc_list, test_acc_list = clf.prune_tree(
            X_train_oh, y_train, X_val_oh, y_val, X_test_oh, y_test
        )
        tr_pred = clf.predict(X_train_oh)
        val_pred = clf.predict(X_val_oh)
        te_pred = clf.predict(X_test_oh)
        tr_acc = np.mean(tr_pred == y_train)
        va_acc = np.mean(val_pred == y_val)
        te_acc = np.mean(te_pred == y_test)
        val_accs.append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_depth = d

        print(
            f"[entropy] depth={d:2d} train={tr_acc:.4f} val={va_acc:.4f} test={te_acc:.4f}"
        )
        # plot val accuracy vs nodes
        plt.figure()
        plt.plot(num_nodes_list, train_acc_list, marker="o", label="Train")
        plt.plot(num_nodes_list, val_acc_list, marker="o", label="Val")
        plt.plot(num_nodes_list, test_acc_list, marker="o", label="Test")
        plt.xlabel("Max Depth")
        plt.ylabel("Accuracy")
        plt.title(f"Decision Tree (entropy) Pruning Depth={d}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(out_folder, f"part_c_entropy_prune_val_vs_nodes_depth_{d}.png")
        )

    # final pruned tree predictions (last entry)
    preds = clf.predict(X_test_oh)
    pd.DataFrame({"result": preds}).to_csv(
        os.path.join(out_folder, "part_c_entropy_pruned_test_predictions.csv"),
        index=False,
    )
    print(
        f"[entropy] Best depth={best_depth}",
        "Saved predictions to",
        os.path.join(out_folder, "part_c_entropy_pruned_test_predictions.csv"),
    )


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python c.py <train.csv> <val.csv> <test.csv> <out_folder>")
        sys.exit(1)
    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
