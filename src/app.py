"""Rerun the California housing K-means grouping steps."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "housing.csv"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
FEATURES = ["Latitude", "Longitude", "MedInc"]


def load_housing(path=DATA_PATH):
    housing = pd.read_csv(path)
    return housing.loc[:, FEATURES].copy()


def split_housing(housing):
    train, test = train_test_split(housing, test_size=0.2, random_state=42)
    return train.copy(), test.copy()


def fit_kmeans(train):
    model = KMeans(n_clusters=6, random_state=42, n_init=10)
    train = train.copy()
    train["cluster"] = pd.Categorical(model.fit_predict(train[FEATURES]))
    return model, train


def predict_clusters(model, test):
    test = test.copy()
    test["cluster"] = pd.Categorical(model.predict(test[FEATURES]))
    return test


def _scatter_clusters(ax, frame, marker="o", size=8, alpha=0.75, labeled=True):
    colors = plt.get_cmap("tab10")
    clusters = sorted(frame["cluster"].unique(), key=int)
    for index, cluster in enumerate(clusters):
        part = frame[frame["cluster"] == cluster]
        ax.scatter(
            part["Longitude"],
            part["Latitude"],
            s=size,
            color=colors(index),
            alpha=alpha,
            marker=marker,
            label=f"cluster {cluster}" if labeled else None,
        )


def save_training_plot(train, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    _scatter_clusters(ax, train)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Training houses by cluster")
    ax.legend(markerscale=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_train_test_plot(train, test, path):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = plt.get_cmap("tab10")
    clusters = sorted(train["cluster"].unique(), key=int)
    for index, cluster in enumerate(clusters):
        part = train[train["cluster"] == cluster]
        held = test[test["cluster"] == cluster]
        color = colors(index)
        ax.scatter(
            part["Longitude"],
            part["Latitude"],
            s=8,
            color=color,
            alpha=0.35,
            label=f"cluster {cluster}",
        )
        ax.scatter(
            held["Longitude"],
            held["Latitude"],
            s=16,
            color=color,
            marker="x",
            alpha=0.9,
        )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Test predictions on the training clusters")
    ax.legend(markerscale=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train_tree(train, test):
    tree = DecisionTreeClassifier(random_state=42)
    y_train = train["cluster"].astype(int)
    y_test = test["cluster"].astype(int)
    tree.fit(train[FEATURES], y_train)
    predictions = tree.predict(test[FEATURES])
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, digits=4)
    return tree, accuracy, report


def save_models(kmeans, tree):
    MODELS.mkdir(parents=True, exist_ok=True)
    kmeans_path = MODELS / "kmeans_model.joblib"
    tree_path = MODELS / "decision_tree_model.joblib"
    joblib.dump(kmeans, kmeans_path)
    joblib.dump(tree, tree_path)
    return kmeans_path, tree_path


def main():
    housing = load_housing()
    train, test = split_housing(housing)
    kmeans, train = fit_kmeans(train)
    save_training_plot(train, REPORTS / "train_clusters.png")
    test = predict_clusters(kmeans, test)
    save_train_test_plot(train, test, REPORTS / "train_test_clusters.png")
    tree, accuracy, report = train_tree(train, test)
    kmeans_path, tree_path = save_models(kmeans, tree)
    print(f"train rows: {len(train)}")
    print(f"test rows: {len(test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(report)
    print(f"saved {kmeans_path}")
    print(f"saved {tree_path}")
    return accuracy


if __name__ == "__main__":
    main()
