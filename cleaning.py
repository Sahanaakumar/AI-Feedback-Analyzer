import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
import spacy

# Load stopwords & spacy model
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))
nlp = spacy.load("en_core_web_sm")

# Load dataset (replace 'reviews.csv' with your dataset filename)
df = pd.read_csv("reviews.csv")
print("Original Data:")
print(df.head())

# Step 1: Drop duplicates & missing
df.drop_duplicates(subset=["text"], inplace=True)
df.dropna(subset=["text"], inplace=True)

# Step 2: Clean text (lowercase, remove links, symbols, mentions)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

df["clean_text"] = df["text"].apply(clean_text)

# Step 3: Remove stopwords
df["clean_text"] = df["clean_text"].apply(
    lambda x: " ".join([word for word in x.split() if word not in stop_words])
)

# Step 4: Lemmatization
def lemmatize_text(text):
    doc = nlp(text)
    return " ".join([token.lemma_ for token in doc])

df["clean_text"] = df["clean_text"].apply(lemmatize_text)

# Save cleaned dataset
df.to_csv("cleaned_reviews.csv", index=False)
print("✅ Cleaned dataset saved as 'cleaned_reviews.csv'")
