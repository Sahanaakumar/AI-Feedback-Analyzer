# feedback_app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

# Optional AI response
try:
    from transformers import pipeline
    generator = pipeline("text2text-generation", model="google/flan-t5-small", device=-1)  # use device=0 if you have GPU
    ai_enabled = True
except Exception as e:
    st.warning("AI model not loaded (transformers not installed or GPU missing). Falling back to rule-based only.")
    generator = None
    ai_enabled = False

# ---------- Sentiment classification ----------
analyzer = SentimentIntensityAnalyzer()

def classify_sentiment(text):
    s = analyzer.polarity_scores(str(text))["compound"]
    if s >= 0.05:
        return "Positive"
    elif s <= -0.05:
        return "Negative"
    else:
        return "Neutral"

# ---------- Rule-based response ----------
def generate_rule_response(feedback, sentiment, customer_name=None):
    name_prefix = f"Hi {customer_name}, " if customer_name else ""
    if sentiment == "Positive":
        return f"{name_prefix}Thank you for your kind feedback! We're glad you liked it."
    elif sentiment == "Negative":
        return f"{name_prefix}We're sorry for your experience. We'll work on improving this."
    else:
        return f"{name_prefix}Thanks for sharing your thoughts!"

# ---------- AI-powered response ----------
def generate_ai_response(feedback, sentiment, max_tokens=50):
    if not ai_enabled:
        return ""
    brief = (feedback[:200] + "...") if len(feedback) > 200 else feedback
    prompt = (
        f"Write a short (<=40 words), polite customer-service response.\n"
        f"Customer feedback: \"{brief}\"\n"
        f"Sentiment: {sentiment}.\nResponse:"
    )
    try:
        out = generator(prompt, max_new_tokens=max_tokens, do_sample=False)
        return out[0]["generated_text"].strip()
    except Exception as e:
        return f"(AI failed: {e})"

# ---------- Streamlit App ----------
st.title("🤖 AI-Driven Customer Feedback Analyzer & Response Generator")

uploaded_file = st.file_uploader("Upload a CSV with feedback", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # pick text column automatically
    text_col = None
    for c in ["clean_text", "text", "reviewText", "review", "content"]:
        if c in df.columns:
            text_col = c
            break
    if not text_col:
        text_col = st.selectbox("Select the text column:", df.columns)

    st.write("Using text column:", text_col)

    # run sentiment analysis
    df["sentiment"] = df[text_col].apply(classify_sentiment)
    df["rule_reply"] = df.apply(lambda r: generate_rule_response(r[text_col], r["sentiment"]), axis=1)

    if st.checkbox("Enable AI-generated replies"):
        df["ai_reply"] = df.apply(lambda r: generate_ai_response(r[text_col], r["sentiment"]), axis=1)
    else:
        df["ai_reply"] = ""

    # show sentiment distribution
    st.subheader("📊 Sentiment Distribution")
    st.bar_chart(df["sentiment"].value_counts())

    # wordcloud
    st.subheader("☁️ WordCloud of Feedback")
    text = " ".join(df[text_col].astype(str))
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots()
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

    # show sample results
    st.subheader("🔍 Sample Results")
    st.write(df[[text_col, "sentiment", "rule_reply", "ai_reply"]].head(10))

    # download option
    st.download_button(
        label="📥 Download Results as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="feedback_analysis_responses.csv",
        mime="text/csv"
    )
