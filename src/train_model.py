import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def load_features_and_labels():
    df = pd.read_csv("../data/cleaned_dataset.csv")
    texts = df['text'].fillna("")
    with open("../data/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    X = vectorizer.transform(texts)
    return X, df['sentiment']

def encode_labels(labels):
    le = LabelEncoder()
    y = le.fit_transform(labels)
    return y, le

def tune_and_train_models(X_train, y_train):
    param_grid_lr = {'C': [0.1, 1, 10]}
    param_grid_svm = {'C': [0.1, 1, 10]}
    param_grid_rf = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
    
    models = {
        "LogisticRegression": GridSearchCV(LogisticRegression(max_iter=1000), param_grid_lr, cv=3, n_jobs=-1),
        "SVM": GridSearchCV(SVC(kernel='linear'), param_grid_svm, cv=3, n_jobs=-1),
        "RandomForest": GridSearchCV(RandomForestClassifier(), param_grid_rf, cv=3, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, max_depth=5)
    }
    
    trained_models = {}
    for name, model in models.items():
        print(f"Training/Tuning {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        if hasattr(model, 'best_params_'):
            print(f"Best params for {name}: {model.best_params_}")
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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    trained_models = tune_and_train_models(X_train, y_train)
    evaluate_models(trained_models, X_test, y_test, label_encoder)

    best_model = trained_models["LogisticRegression"]
    with open("../data/logistic_regression_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("../data/label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
