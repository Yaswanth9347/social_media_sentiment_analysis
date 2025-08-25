#api.py
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

with open("data/logistic_regression_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("data/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)
with open("data/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

import streamlit as st
import requests

user_input = st.text_input("Enter text for sentiment analysis:")

if user_input:
    response = requests.post("http://127.0.0.1:5000/predict", json={"text": user_input})
    sentiment = response.json().get("sentiment")
    st.write(f"Predicted Sentiment: **{sentiment}**")

def preprocess_text(text):
    # Add your preprocessing logic here or import from preprocess.py
    return text.lower()  # Simplified example

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text", "")
    processed_text = preprocess_text(text)
    features = vectorizer.transform([processed_text])
    pred = model.predict(features)
    sentiment = label_encoder.inverse_transform(pred)[0]
    return jsonify({"sentiment": sentiment})

@app.route("/", methods=["GET"])
def home():
    return "Flask Sentiment Analysis API is running. Use POST /predict to get sentiment."

if __name__ == "__main__":
    app.run(debug=True)