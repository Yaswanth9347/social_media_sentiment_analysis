#visualize.py
import seaborn as sns
import matplotlib.pyplot as plt

def plot_sentiment_distribution(df, sentiment_col):
    plt.figure(figsize=(6,4))
    sns.countplot(x=sentiment_col, data=df)
    plt.title("Sentiment Distribution")
    plt.show()

# Call this function in your evaluation script or separately:
plot_sentiment_distribution(df, 'sentiment')