# Sentiment Analysis of Social Media Tweets

## Project Overview
This project implements a sentiment analysis system to classify social media tweets into Positive, Negative, Neutral, or Irrelevant categories. It includes data preprocessing, feature extraction, model training, evaluation, and deployment as a web app and API.

## Features
- Real-time sentiment prediction via Flask API
- Interactive dashboard using Streamlit for visualization
- Preprocessing pipelines handling text cleaning and tokenization
- Multiple classification algorithms comparison (LogisticRegression, SVM, Naive Bayes)
- Support for further improvements with embeddings and deep learning

## Setup Instructions

### Prerequisites
- Python 3.8+
- Git (optional but recommended)

### Installation
1. Clone the repo:
git clone <your-repo-url>
cd <repo-folder>

text

2. Create virtual environment and activate it:
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate

text

3. Install dependencies:
pip install -r requirements.txt

text

### Data Preparation
- Download Kaggle dataset and place it in `/data` folder.
- Clean and preprocess data using:
python src/load_and_preprocess.py

text

### Model Training
python src/train_model.py

text

### Evaluation
python src/evaluate_model.py

text

### Running the Dashboard (Streamlit)
streamlit run app/app.py

text

### Running the API Server (Flask)
python app/api.py

text

### Testing the API
python src/test_api.py

text

## Future Work
- Hyperparameter tuning and advanced embeddings
- Real-time streaming integration
- Production-grade deployment with Docker and cloud infrastructure

---

## 3. Tips on Setting Up Git and Version Control

- Initialize Git in your project folder (if not already):

git init

text

- Create a `.gitignore` file to exclude environment and data files:

venv/
pycache/
*.pyc
.DS_Store
data/
*.pkl

text

- Add files and commit changes:

git add .
git commit -m "Initial commit: project setup and core implementation"

text

- Set up a remote repo (GitHub, GitLab, etc.) and push:

git remote add origin <repo-url>
git branch -M main
git push -u origin main

text

- Commit regularly with descriptive messages.
- Use branches to develop features or fix bugs safely.

---