#feature_extraction.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

def extract_tfidf_features(texts, max_features=5000):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1,2))
    features = vectorizer.fit_transform(texts)
    return features, vectorizer

if __name__ == "__main__":
    # Load cleaned dataset
    df = pd.read_csv("../data/cleaned_dataset.csv")

    text_column = "text"
    
    # Handle missing values by filling with empty string
    texts = df[text_column].fillna("")

    # Extract features
    X, vectorizer = extract_tfidf_features(texts)

    print(f"TF-IDF feature matrix shape: {X.shape}")

    # Save vectorizer for later use
    with open("../data/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)