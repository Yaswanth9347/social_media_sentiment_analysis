#load_data.py
import pandas as pd


def load_dataset(file_path):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    return df


def basic_eda(df, text_col, sentiment_col):
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nSample data:")
    print(df.head())


    print("\nMissing values:")
    print(df.isnull().sum())


    print("\nSentiment distribution:")
    print(df[sentiment_col].value_counts())


    print("\nSample tweets per sentiment:")
    for sentiment in df[sentiment_col].unique():
        print(f"\nSentiment: {sentiment}")
        print(df[df[sentiment_col] == sentiment][text_col].sample(3))


if __name__ == "__main__":
    file_path = "/home/yaswanth/Videos/Sentiment/data/twitter_training.csv"  # Update with your dataset filename
    text_column = "text"                     # Update with actual text column name in your dataset
    sentiment_column = "sentiment"                  # Update with actual sentiment column name


    data = load_dataset(file_path)
    basic_eda(data, text_column, sentiment_column)


