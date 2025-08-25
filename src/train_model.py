#train_model.py
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def load_features_and_labels():
    # Load cleaned data
    df = pd.read_csv("../data/cleaned_dataset.csv")
    texts = df['text'].fillna("")  # This will replace NaNs with empty string
    labels = df['sentiment']


    # Load saved TF-IDF vectorizer and transform texts
    with open("../data/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    X = vectorizer.transform(texts)


    return X, labels


def encode_labels(labels):
    le = LabelEncoder()
    y = le.fit_transform(labels)
    return y, le


def train_classifiers(X_train, y_train):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel='linear'),
        "NaiveBayes": MultinomialNB()
    }
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
    return trained_models


def evaluate_models(models, X_test, y_test, label_encoder):
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        y_pred = model.predict(X_test)
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    X, labels = load_features_and_labels()
    y, label_encoder = encode_labels(labels)


    # Split dataset (e.g., 80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


    trained_models = train_classifiers(X_train, y_train)


    evaluate_models(trained_models, X_test, y_test, label_encoder)


    # Save the best-performing model (example: Logistic Regression)
    best_model = trained_models["LogisticRegression"]
    with open("../data/logistic_regression_model.pkl", "wb") as f:
        pickle.dump(best_model, f)


    # Save the label encoder for decoding predictions later
    with open("../data/label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)