import numpy as np
import pandas as pd
import copy

CURRENT_CRITERION = "entropy"
DISCRETE_THRESHOLD = 20


def calc_entropy(y):
    counts = np.bincount(y)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs + 1e-9))


def calc_gini(y):
    counts = np.bincount(y)
    probs = counts / counts.sum()
    return 1.0 - np.sum(probs**2)


def set_global_criterion(c):
    global CURRENT_CRITERION
    if c not in ("entropy", "gini"):
        raise ValueError("criterion must be 'entropy' or 'gini'")
    CURRENT_CRITERION = c


def impurity_from_labels(y):
    if CURRENT_CRITERION == "entropy":
        return calc_entropy(y)
    else:
        return calc_gini(y)


def calc_information_gain_twoway(X, y, feature_index):
    # Continuous feature: split at median threshold
    threshold = np.median(X[:, feature_index].astype(float))
    parent_imp = impurity_from_labels(y)

    left_mask = X[:, feature_index].astype(float) <= threshold
    right_mask = ~left_mask
    if left_mask.sum() == 0 or right_mask.sum() == 0:
        return 0, threshold

    n = len(y)
    e_left = impurity_from_labels(y[left_mask])
    e_right = impurity_from_labels(y[right_mask])
    child_imp = (left_mask.sum() / n) * e_left + (right_mask.sum() / n) * e_right
    info_gain = parent_imp - child_imp
    return info_gain, threshold


def calc_information_gain_multiway(X, y, feature_index):
    # Discrete feature: split into all unique values
    parent_imp = impurity_from_labels(y)
    thresholds = np.unique(X[:, feature_index])
    n = len(y)

    child_imp = 0.0
    for t in thresholds:
        mask = X[:, feature_index] == t
        if mask.sum() == 0:
            continue
        e_child = impurity_from_labels(y[mask])
        child_imp += (mask.sum() / n) * e_child
    info_gain = parent_imp - child_imp
    return info_gain, thresholds


def calc_information_gain(X, y, feature_index, feature_type):
    # feature_type: 1 for discrete, 0 for continuous
    if feature_type == 1:
        return calc_information_gain_multiway(X, y, feature_index)
    else:
        return calc_information_gain_twoway(X, y, feature_index)


class DecisionTreeNode:
    def __init__(
        self,
        feature=None,
        thresholds=None,
        children=None,
        value=None,
        is_leaf=False,
        label_counts=None,
        majority_label=None,
    ):
        self.feature = feature
        self.thresholds = thresholds
        self.children = children if children is not None else []
        self.value = value
        self.is_leaf = is_leaf
        self.label_counts = label_counts
        self.majority_label = majority_label


def calc_feature_types(X, discrete_threshold=DISCRETE_THRESHOLD):
    feature_types = np.zeros(X.shape[1], dtype=int)
    for i in range(X.shape[1]):
        unique_values = np.unique(X[:, i])
        feature_types[i] = 1 if len(unique_values) <= discrete_threshold else 0
    return feature_types


def calc_best_feature(X, y, feature_types):
    best_gain, best_feature, best_split_info = -1, -1, None
    for i in range(X.shape[1]):
        gain, split_info = calc_information_gain(X, y, i, feature_types[i])
        if gain > best_gain:
            best_gain, best_feature, best_split_info = gain, i, split_info
    return best_feature, best_split_info


class DecisionTree:
    def __init__(self, X, y, max_depth=None, criterion="entropy"):
        set_global_criterion(criterion)
        self.X = X
        self.y = y
        self.max_depth = max_depth
        self.root = None
        self.feature_types = calc_feature_types(X)

    def init_root(self):
        self.root = DecisionTreeNode()

    def fit(self):
        self.init_root()
        self.build(self.root, self.X, self.y, depth=0)

    def build(self, node, X_node, y_node, depth):
        # Stopping conditions
        node.label_counts = np.bincount(y_node)
        node.majority_label = np.argmax(node.label_counts)
        if len(np.unique(y_node)) == 1:
            node.value = y_node[0]
            node.is_leaf = True
            return
        if self.max_depth is not None and depth >= self.max_depth:
            node.value = np.bincount(y_node).argmax()
            node.is_leaf = True
            return

        # Best split
        best_feature, split_info = calc_best_feature(X_node, y_node, self.feature_types)
        if best_feature == -1:
            node.value = np.bincount(y_node).argmax()
            node.is_leaf = True
            return

        node.feature = best_feature

        # Discrete feature split
        if self.feature_types[best_feature] == 1:
            node.thresholds = np.unique(X_node[:, best_feature])
            for t in node.thresholds:
                mask = X_node[:, best_feature] == t
                X_child = X_node[mask]
                y_child = y_node[mask]
                if len(y_child) == 0:
                    continue
                child = DecisionTreeNode()
                node.children.append(child)
                self.build(child, X_child, y_child, depth + 1)

        # Continuous feature split
        else:
            threshold = split_info
            node.thresholds = threshold
            left_mask = X_node[:, best_feature].astype(float) <= threshold
            right_mask = ~left_mask

            for mask in [left_mask, right_mask]:
                X_child = X_node[mask]
                y_child = y_node[mask]
                if len(y_child) == 0:
                    continue
                child = DecisionTreeNode()
                node.children.append(child)
                self.build(child, X_child, y_child, depth + 1)

    def predict_sample(self, node, sample):
        if node.value is not None:
            return node.value

        val = sample[node.feature]

        if self.feature_types[node.feature] == 1:  # discrete feature
            for i, t in enumerate(node.thresholds):
                if val == t:
                    return self.predict_sample(node.children[i], sample)
            return self.predict_sample(node.children[0], sample)  # unseen category

        else:
            if float(val) <= float(node.thresholds):
                return self.predict_sample(node.children[0], sample)
            else:
                return self.predict_sample(node.children[1], sample)

    def predict(self, X):
        return np.array([self.predict_sample(self.root, s) for s in X])

    def count_nodes(self, node=None):
        node = node or self.root
        if node.is_leaf:
            return 1
        return 1 + sum(self.count_nodes(child) for child in node.children)

    def get_all_non_leaf_nodes(self, node=None):
        node = node or self.root
        if node.is_leaf:
            return []
        nodes = [node]
        for child in node.children:
            nodes.extend(self.get_all_non_leaf_nodes(child))
        return nodes

    def prune_node(self, node):
        node.is_leaf = True
        node.value = node.majority_label
        node.children = []
        node.feature = None
        node.thresholds = None

    def prune_tree(self, X_train, y_train, X_val, y_val, X_test, y_test):
        num_nodes = [self.count_nodes()]
        train_acc = [np.mean(self.predict(X_train) == y_train)]
        val_acc = [np.mean(self.predict(X_val) == y_val)]
        test_acc = [np.mean(self.predict(X_test) == y_test)]
        improved = True
        while improved:
            improved = False
            current_best_val = val_acc[-1]
            best_node = None

            for node in self.get_all_non_leaf_nodes():
                # Backup node
                backup = (
                    node.is_leaf,
                    node.value,
                    node.feature,
                    node.thresholds,
                    node.children,
                )

                self.prune_node(node)
                val_score = np.mean(self.predict(X_val) == y_val)

                if val_score > current_best_val:
                    current_best_val = val_score
                    best_node = node

                # Restore
                (
                    node.is_leaf,
                    node.value,
                    node.feature,
                    node.thresholds,
                    node.children,
                ) = backup

            if best_node is not None:
                self.prune_node(best_node)
                improved = True
                num_nodes.append(self.count_nodes())
                train_acc.append(np.mean(self.predict(X_train) == y_train))
                val_acc.append(current_best_val)
                test_acc.append(np.mean(self.predict(X_test) == y_test))
        return num_nodes, train_acc, val_acc, test_acc


# other utility functions for data handling and evaluation


def load_raw_data(train_path, val_path, test_path):
    train_df = pd.read_csv(train_path, dtype=object)
    val_df = pd.read_csv(val_path, dtype=object)
    test_df = pd.read_csv(test_path, dtype=object)
    return train_df, val_df, test_df


def encode_dataframe(df, mappings=None):
    df_encoded = df.copy(deep=True)
    new_mappings = {} if mappings is None else mappings

    for col in df_encoded.columns:
        if df_encoded[col].dtype == object:
            if mappings is None:  # Train set
                unique_vals = sorted(df_encoded[col].dropna().unique().tolist())
                new_mappings[col] = {val: i for i, val in enumerate(unique_vals)}

            # Map using existing mapping (unknowns map to -1)
            df_encoded[col] = (
                df_encoded[col].map(new_mappings[col]).fillna(-1).astype(int)
            )
        else:
            df_encoded[col] = (
                pd.to_numeric(df_encoded[col], errors="coerce").fillna(-1).astype(int)
            )

    return df_encoded, new_mappings


def split_features_labels(df):
    X = df.drop(columns=["result"]).to_numpy(dtype=int)
    y = df["result"].astype(int).to_numpy()
    return X, y


def one_hot_encode(X, mappings=None):
    X_encoded_parts = []
    new_mappings = {}

    if mappings is None:
        for i in range(X.shape[1]):
            col = X[:, i]
            uniques = np.unique(col)
            if len(uniques) <= DISCRETE_THRESHOLD:
                # store mapping
                new_mappings[i] = sorted(uniques.tolist())

                # one-hot encode
                one_hot = np.zeros((X.shape[0], len(uniques)))
                for j, val in enumerate(uniques):
                    one_hot[:, j] = (col == val).astype(int)
                X_encoded_parts.append(one_hot)
            else:
                X_encoded_parts.append(col.reshape(-1, 1))

        X_encoded = np.concatenate(X_encoded_parts, axis=1)
        return X_encoded, new_mappings
    else:
        for i in range(X.shape[1]):
            col = X[:, i]
            if i in mappings:
                uniques = mappings[i]
                one_hot = np.zeros((X.shape[0], len(uniques)))
                for j, val in enumerate(uniques):
                    one_hot[:, j] = (col == val).astype(int)
                X_encoded_parts.append(one_hot)
            else:
                X_encoded_parts.append(col.reshape(-1, 1))

        X_encoded = np.concatenate(X_encoded_parts, axis=1)
        return X_encoded, mappings


def evaluate_depths(X_train, y_train, X_val, y_val, X_test, y_test, depths, criterion):
    train_accs, val_accs, test_accs = [], [], []
    best_depth, best_val_acc = None, -1

    for d in depths:
        dt = DecisionTree(X_train, y_train, max_depth=d, criterion=criterion)
        dt.fit()

        train_pred = dt.predict(X_train)
        val_pred = dt.predict(X_val)
        test_pred = dt.predict(X_test)

        train_acc = np.mean(train_pred == y_train)
        val_acc = np.mean(val_pred == y_val)
        test_acc = np.mean(test_pred == y_test)

        train_accs.append(train_acc)
        val_accs.append(val_acc)
        test_accs.append(test_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_depth = d

        print(
            f"[{criterion}] depth={d:2d} train={train_acc:.4f} val={val_acc:.4f} test={test_acc:.4f}"
        )

    return best_depth, train_accs, val_accs, test_accs
