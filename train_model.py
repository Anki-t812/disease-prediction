"""Train a Random Forest on the symptom dataset and save it to disk.

Run from the project folder:
    python train_model.py
"""
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import MODEL_PATH, RANDOM_STATE, TEST_SIZE, TEST_PATH
from data_utils import load_dataset, split_features_labels


def main(show_plot=True):
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")

    X, y = split_features_labels(df)
    print(f"Symptoms: {X.shape[1]} | Diseases: {y.nunique()}")

    # Stratified split keeps the disease proportions the same in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    # The held-out split comes from Training.csv and can be too easy because
    # the dataset has many near-identical rows. Testing.csv is a fairer check.
    print("Evaluation on Testing.csv:")
    test_df = load_dataset(TEST_PATH)
    X_ext, y_ext = split_features_labels(test_df)
    X_ext = X_ext.reindex(columns=X.columns, fill_value=0)
    ext_pred = model.predict(X_ext)
    print(f"Accuracy: {accuracy_score(y_ext, ext_pred):.4f}\n")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    if show_plot:
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=False, cmap="Blues",
                    xticklabels=model.classes_, yticklabels=model.classes_)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
