import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score

def load_model_and_vectorizer(model_path, vectorizer_path, label_encoder_path):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    with open(label_encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    return model, vectorizer, label_encoder

def evaluate_model(model, X_test, y_test, label_encoder):
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.show()

def cross_validate_model(model, X, y):
    scores = cross_val_score(model, X, y, cv=5)
    print(f"Cross-validation accuracy scores: {scores}")
    print(f"Average CV accuracy: {scores.mean():.4f}")

if __name__ == "__main__":
    df = pd.read_csv("../data/cleaned_dataset.csv")
    texts = df['text'].fillna("")
    labels = df['sentiment']
    model, vectorizer, label_encoder = load_model_and_vectorizer(
        "../data/logistic_regression_model.pkl",
        "../data/tfidf_vectorizer.pkl",
        "../data/label_encoder.pkl"
    )
    X = vectorizer.transform(texts)
    y = label_encoder.transform(labels)
    cross_validate_model(model, X, y)
    evaluate_model(model, X, y, label_encoder)
