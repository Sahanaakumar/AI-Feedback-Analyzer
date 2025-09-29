import streamlit as st
from textblob import TextBlob
import re

# ---------- Rule-Based Response Function ----------
def generate_response(feedback, sentiment):
    feedback_lower = feedback.lower()
    
    if "late" in feedback_lower or "delay" in feedback_lower:
        return "⏳ We sincerely apologize for the delay in your delivery. We'll work on improving speed."
    elif "bad" in feedback_lower or "not good" in feedback_lower or "poor" in feedback_lower:
        return "❌ We’re sorry to hear about your experience. We’ll improve our quality."
    elif "expensive" in feedback_lower or "price" in feedback_lower:
        return "💰 Thanks for your feedback! We'll review our pricing to serve you better."
    elif "good" in feedback_lower or "happy" in feedback_lower or "excellent" in feedback_lower:
        return "✅ Thank you for your kind words! We're glad you’re satisfied."
    else:
        if sentiment == "Positive":
            return "😊 Thank you for your kind feedback! We're glad you liked it."
        elif sentiment == "Negative":
            return "😔 We’re sorry for your experience. We'll work on improving this."
        else:
            return "💬 Thanks for sharing your thoughts!"

# ---------- Sentiment Classification ----------
def analyze_sentiment(feedback):
    polarity = TextBlob(feedback).sentiment.polarity
    if polarity > 0.1:
        return "Positive"
    elif polarity < -0.1:
        return "Negative"
    else:
        return "Neutral"

# ---------- Keyword Extraction ----------
def extract_keywords(feedback):
    words = re.findall(r'\b\w+\b', feedback.lower())
    stopwords = {"the", "is", "was", "and", "a", "to", "in", "of", "for", "on", "it", "with"}
    keywords = [w for w in words if w not in stopwords]
    return ", ".join(keywords[:5]) if keywords else "No keywords found"

# ---------- Streamlit UI ----------
st.set_page_config(page_title="AI Feedback Analyzer", page_icon="🤖", layout="centered")

st.title("🤖 AI-Powered Customer Feedback Analyzer")
st.write("Analyze customer feedback instantly with **Sentiment Analysis, Keywords, and Auto-Response.**")

feedback = st.text_area("✍️ Enter customer feedback here:")

if st.button("Analyze Feedback"):
    if feedback.strip():
        sentiment = analyze_sentiment(feedback)
        response = generate_response(feedback, sentiment)
        keywords = extract_keywords(feedback)

        st.success("✅ Analysis Complete")

        st.subheader("📊 Sentiment")
        st.info(sentiment)

        st.subheader("🔑 Extracted Keywords")
        st.write(keywords)

        st.subheader("💡 Suggested Response")
        st.write(response)
    else:
        st.warning("⚠️ Please enter some feedback before analyzing.")
