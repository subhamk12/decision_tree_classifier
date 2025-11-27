import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

# Import DecisionTree from parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decision_tree import load_raw_data
from decision_tree import encode_dataframe
from decision_tree import split_features_labels


def run(train_path, val_path, test_path, out_folder):
    os.makedirs(out_folder, exist_ok=True)
    train_df, val_df, test_df = load_raw_data(train_path, val_path, test_path)
    train_encoded, mappings = encode_dataframe(train_df)
    val_encoded, _ = encode_dataframe(val_df, mappings)
    test_encoded, _ = encode_dataframe(test_df, mappings)

    X_train, y_train = split_features_labels(train_encoded)
    X_val, y_val = split_features_labels(val_encoded)
    X_test, y_test = split_features_labels(test_encoded)

    depths = [15, 25, 35, 45]
    train_acc = []
    test_acc = []
    best_model = None
    best_val = -1
    for d in depths:
        clf = DecisionTreeClassifier(criterion="entropy", max_depth=d)
        clf.fit(X_train, y_train)
        tr_acc = clf.score(X_train, y_train)
        te_acc = clf.score(X_test, y_test)
        val_acc = clf.score(X_val, y_val)
        train_acc.append(tr_acc)
        test_acc.append(te_acc)
        if val_acc > best_val:
            best_val = val_acc
            best_model = clf
        print(f"depth={d} train={tr_acc:.4f} val={val_acc:.4f} test={te_acc:.4f}")

    plt.figure()
    plt.plot(depths, train_acc, marker="o", label="train")
    plt.plot(depths, test_acc, marker="o", label="test")
    plt.xlabel("max depth")
    plt.ylabel("accuracy")
    plt.legend()
    plt.savefig(os.path.join(out_folder, "part_e_entropy_depth_plot.png"))

    # Part (ii): ccp_alpha sweep
    alphas = [0.0, 0.0001, 0.0003, 0.0005]
    train_acc2 = []
    test_acc2 = []
    best_model2 = None
    best_val2 = -1
    best_alpha = None
    for a in alphas:
        clf2 = DecisionTreeClassifier(criterion="entropy", ccp_alpha=a)
        clf2.fit(X_train, y_train)
        tr_acc = clf2.score(X_train, y_train)
        te_acc = clf2.score(X_test, y_test)
        val_acc = clf2.score(X_val, y_val)
        train_acc2.append(tr_acc)
        test_acc2.append(te_acc)
        if val_acc > best_val2:
            best_val2 = val_acc
            best_model2 = clf2
            best_alpha = a
        print(f"ccp_alpha={a} train={tr_acc:.4f} val={val_acc:.4f} test={te_acc:.4f}")

    plt.figure()
    plt.plot(alphas, train_acc2, marker="o", label="train")
    plt.plot(alphas, test_acc2, marker="o", label="test")
    plt.xlabel("ccp_alpha")
    plt.ylabel("accuracy")
    plt.legend()
    plt.savefig(os.path.join(out_folder, "part_e_entropy_ccpalpha_plot.png"))

    # Choose best among best_model and best_model2 based on validation
    candidates = [(best_model, best_val), (best_model2, best_val2)]
    candidates = [c for c in candidates if c[0] is not None]
    final_model = max(candidates, key=lambda x: x[1])[0]
    preds = final_model.predict(X_test)
    pd.DataFrame({"result": preds}).to_csv(
        os.path.join(out_folder, "part_e_entropy_bestccpalpha_predictions.csv"),
        index=False,
    )
    print(
        f"[entropy] Best alpha={best_alpha}",
        "Saved predictions to",
        os.path.join(out_folder, "part_e_entropy_bestccpalpha_predictions.csv"),
    )


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python e.py <train.csv> <val.csv> <test.csv> <out_folder>")
        sys.exit(1)
    run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
