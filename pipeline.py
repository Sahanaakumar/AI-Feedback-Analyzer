# Day 2 - Sentiment Analysis + Topic Extraction + Visualization

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# --------------------------
# 1. Load dataset
# --------------------------
df = pd.read_csv("cleaned_reviews.csv")   # change file name to your dataset
df = df.dropna(subset=["clean_text"])    # keep only rows with text

# --------------------------
# 2. Sentiment Analysis (VADER)
# --------------------------
analyzer = SentimentIntensityAnalyzer()

def classify_sentiment(text):
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

df["sentiment"] = df["clean_text"].apply(classify_sentiment)

# --------------------------
# 3. Topic Extraction (TF-IDF on negative reviews)
# --------------------------
negative_reviews = df[df["sentiment"] == "Negative"]

vectorizer = TfidfVectorizer(stop_words="english", max_features=20)
X = vectorizer.fit_transform(negative_reviews["clean_text"])
top_negative_words = vectorizer.get_feature_names_out()

print("\nTop Complaint Keywords:")
print(top_negative_words)

# --------------------------
# 4. Visualization
# --------------------------

# Sentiment Distribution
sns.countplot(x="sentiment", data=df)
plt.title("Sentiment Distribution")
plt.show()
plt.savefig("sentiment_distribution.png")

# WordCloud for Negative Feedback
text = " ".join(negative_reviews["clean_text"])
wc = WordCloud(width=800, height=400, background_color="white").generate(text)

plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud of Complaints")
plt.show()
plt.savefig("wordcloud.png")
