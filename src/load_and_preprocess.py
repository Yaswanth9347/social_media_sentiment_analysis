#load_and_preprocess.py
import pandas as pd
from preprocess import preprocess_dataframe

def load_dataset(file_path):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()  # Clean column names
    return df

if __name__ == "__main__":
    file_path = "/home/yaswanth/Videos/Sentiment/data/twitter_training.csv"
    text_column = "text"
    sentiment_column = "sentiment"
    
    df = load_dataset(file_path)
    print("Before preprocessing:")
    print(df[text_column].head())

    df = preprocess_dataframe(df, text_column)

    print("After preprocessing:")
    print(df[text_column].head())

    # Save cleaned version if needed
    df.to_csv("../data/cleaned_dataset.csv", index=False)