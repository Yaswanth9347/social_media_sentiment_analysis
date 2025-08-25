import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def extract_tfidf_features(texts, max_features=10000):  # increased from 5000
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1,3))  # include trigrams
    features = vectorizer.fit_transform(texts)
    return features, vectorizer

if __name__ == "__main__":
    df = pd.read_csv("../data/cleaned_dataset.csv")
    texts = df['text'].fillna("")
    X, vectorizer = extract_tfidf_features(texts)
    print(f"TF-IDF feature matrix shape: {X.shape}")
    with open("../data/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)