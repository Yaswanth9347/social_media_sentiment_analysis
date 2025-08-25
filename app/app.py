#app.py
import pandas as pd
import seaborn as sns
import streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud

@st.cache_data
def load_data():
    df = pd.read_csv("/home/yaswanth/Videos/Sentiment/data/cleaned_dataset.csv")
    return df

def plot_sentiment_distribution(df):
    st.subheader("Sentiment Distribution")
    plt.figure(figsize=(6,4))
    sns.countplot(x='sentiment', data=df)
    plt.xticks(rotation=45)
    st.pyplot(plt.gcf())

def plot_wordcloud(text, title):
    wordcloud = WordCloud(width=600, height=300, background_color='white').generate(text)
    plt.figure(figsize=(8,4))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    st.pyplot(plt.gcf())

def main():
    st.title("Sentiment Analysis Dashboard")
    df = load_data()

    plot_sentiment_distribution(df)

    sentiments = df['sentiment'].unique()
    selected_sentiment = st.selectbox("Select sentiment to view word cloud", sentiments)

    filtered_text = " ".join(df[df['sentiment'] == selected_sentiment]['text'].dropna())
    plot_wordcloud(filtered_text, f"Word Cloud for {selected_sentiment} Tweets")

if __name__ == "__main__":
    main()