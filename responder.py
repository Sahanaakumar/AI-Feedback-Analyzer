# day3_responder.py
import pandas as pd
import os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --------- Utility: find text column ----------
def find_text_column(df):
    candidates = ["clean_text", "text", "reviewText", "review_body", "review", "content", "Text"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: pick the first string-like column
    for col in df.columns:
        if df[col].dtype == object:
            return col
    raise RuntimeError("No text column found in dataframe.")

# --------- Load dataset ----------
INPUT_CSV = "cleaned_reviews.csv"   # change if needed
if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"{INPUT_CSV} not found. Put cleaned CSV in project folder or update INPUT_CSV.")

df = pd.read_csv(INPUT_CSV)
print("Columns in dataset:", df.columns.tolist())

text_col = find_text_column(df)
print("Using text column:", text_col)

# --------- Sentiment (VADER) if absent ----------
if "sentiment" not in df.columns:
    print("No 'sentiment' column found — computing with VADER...")
    analyzer = SentimentIntensityAnalyzer()
    def classify_sentiment(text):
        s = analyzer.polarity_scores(str(text))["compound"]
        if s >= 0.05:
            return "Positive"
        elif s <= -0.05:
            return "Negative"
        else:
            return "Neutral"
    df["sentiment"] = df[text_col].apply(classify_sentiment)
else:
    print("'sentiment' column found — using existing values.")

# --------- Simple rule-based response generator ----------
def generate_rule_response(feedback, sentiment, customer_name=None):
    # personalize if we have a name
    name_prefix = f"Hi {customer_name}, " if customer_name else ""
    if sentiment == "Positive":
        return f"{name_prefix}Thank you for your kind feedback! We're glad you liked it. If there's anything else we can do, please let us know."
    elif sentiment == "Negative":
        return f"{name_prefix}We're sorry for your experience. We appreciate the feedback and will work on improving this. Could you share more details so we can help?"
    else:
        return f"{name_prefix}Thanks for sharing your thoughts! We appreciate your input and will use it to improve."

df["suggested_reply_rule"] = df.apply(lambda r: generate_rule_response(r[text_col], r["sentiment"]), axis=1)

# --------- Optional: AI-powered response using Hugging Face (flan-t5-small) ----------
# --------- Optional: AI-powered response using Hugging Face (flan-t5-small) ----------
use_ai_model = True   # set to False to skip AI responses
if use_ai_model:
    try:
        from transformers import pipeline
        print("Loading model 'google/flan-t5-small' (this may take a minute the first time)...")
        # CPU: device=-1, GPU: device=0
        generator = pipeline("text2text-generation", model="google/flan-t5-small", device=0)

        def generate_ai_response(feedback, sentiment, topic=None, max_tokens=64):
            brief = (feedback[:400] + "...") if len(feedback) > 400 else feedback
            prompt = (
                f"Write a short (<=40 words), polite customer-service response.\n"
                f"Customer feedback: \"{brief}\"\n"
                f"Sentiment: {sentiment}.\n"
            )
            if topic:
                prompt += f"Key issue: {topic}.\n"
            prompt += "Response:"
            out = generator(prompt, max_new_tokens=max_tokens, do_sample=False)
            return out[0]["generated_text"].strip()

        # --- Process dataset in batches ---
        BATCH_SIZE = 200    # process 200 rows at a time (tune this for speed)
        total_rows = len(df)
        print(f"Generating AI replies for {total_rows} rows in batches of {BATCH_SIZE}...")

        ai_replies = []
        for start in range(0, total_rows, BATCH_SIZE):
            end = min(start + BATCH_SIZE, total_rows)
            print(f"Processing rows {start} → {end}...")
            batch_replies = []
            for i, row in df.iloc[start:end].iterrows():
                try:
                    batch_replies.append(generate_ai_response(row[text_col], row["sentiment"]))
                except Exception as e:
                    print(f"AI generation failed for row {i}: {e}")
                    batch_replies.append("")
            df.loc[df.index[start:end], "suggested_reply_ai"] = batch_replies

            # --- Save after every batch to avoid data loss ---
            df.to_csv("responses_saved_progress.csv", index=False)
            print(f"✅ Saved progress up to row {end}")

        print("🎉 AI replies generated for all rows.")

    except Exception as e:
        print("WARNING: Failed to load/generate with transformer model. Falling back to rule-based. Error:", e)
        df["suggested_reply_ai"] = ""  # fill blanks
else:
    df["suggested_reply_ai"] = ""


# --------- Save results ----------
OUT_CSV = "responses_saved.csv"
df.to_csv(OUT_CSV, index=False)
print(f"✅ Responses saved to {OUT_CSV}. Columns added: 'suggested_reply_rule', 'suggested_reply_ai' (may be empty if model failed).")

# --------- Quick test print ----------
print("\nSample outputs (first 5 rows):")
print(df[[text_col, "sentiment", "suggested_reply_rule", "suggested_reply_ai"]].head(5).to_string(index=False))
