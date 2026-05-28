import re
import ssl
import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from collections import Counter

def download_nltk_resources():
    """
    Downloads the VADER lexicon required for sentiment analysis.
    This function also handles SSL issues that sometimes happen on Mac.
    """
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        try:
            nltk.download("vader_lexicon")
        except Exception:
            ssl._create_default_https_context = ssl._create_unverified_context
            nltk.download("vader_lexicon")


download_nltk_resources()
sentiment_analyzer = SentimentIntensityAnalyzer()


def clean_text(text):
    """
    Cleans customer feedback text.
    """
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

    
def detect_sentiment(text):
    """
    Detects sentiment using VADER.
    Returns Positive, Neutral, or Negative.
    """
    score = sentiment_analyzer.polarity_scores(text)["compound"]

    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def classify_feedback_category(text):
    """
    Classifies feedback into business categories using keyword rules.
    """
    text = text.lower()

    category_keywords = {
        "Delivery": ["delivery", "late", "shipping", "arrived", "courier", "parcel"],
        "Product Quality": ["quality", "broken", "damaged", "defective", "poor", "faulty"],
        "Price": ["price", "expensive", "cheap", "cost", "overpriced", "money"],
        "Customer Service": ["service", "staff", "support", "rude", "helpful", "agent"],
        "Refund": ["refund", "return", "exchange", "money back"],
        "Website/App Issue": ["website", "app", "login", "checkout", "payment error", "bug"],
    }

    for category, keywords in category_keywords.items():
        for keyword in keywords:
            if keyword in text:
                return category

    return "Other"


def extract_top_keywords(text_series, top_n=10):
    """
    Extracts the most common useful words from all feedback.
    """
    stop_words = {
        "the", "and", "is", "in", "to", "of", "for", "a", "an", "it", "this", "that",
        "was", "were", "with", "on", "at", "my", "i", "you", "they", "we", "very",
        "not", "but", "so", "as", "be", "have", "has", "had"
    }

    words = []

    for text in text_series:
        cleaned = clean_text(text)
        for word in cleaned.split():
            if word not in stop_words and len(word) > 2:
                words.append(word)

    return Counter(words).most_common(top_n)


def analyse_feedback_dataframe(df, text_column):
    """
    Full feedback analysis pipeline.
    """
    analysed_df = df.copy()

    analysed_df["clean_text"] = analysed_df[text_column].apply(clean_text)
    analysed_df["sentiment"] = analysed_df["clean_text"].apply(detect_sentiment)
    analysed_df["feedback_category"] = analysed_df["clean_text"].apply(classify_feedback_category)

    return analysed_df


def create_feedback_summary_stats(analysed_df):
    """
    Creates basic dashboard statistics.
    """
    stats = {
        "total_feedback": len(analysed_df),
        "positive_count": int((analysed_df["sentiment"] == "Positive").sum()),
        "neutral_count": int((analysed_df["sentiment"] == "Neutral").sum()),
        "negative_count": int((analysed_df["sentiment"] == "Negative").sum()),
        "top_categories": analysed_df["feedback_category"].value_counts(),
        "sentiment_counts": analysed_df["sentiment"].value_counts(),
    }

    return stats


def build_feedback_ai_prompt(analysed_df, top_keywords):
    """
    Builds a prompt for Groq to generate business insights.
    """
    total = len(analysed_df)

    sentiment_counts = analysed_df["sentiment"].value_counts().to_dict()
    category_counts = analysed_df["feedback_category"].value_counts().to_dict()

    negative_examples = analysed_df[
        analysed_df["sentiment"] == "Negative"
    ].head(5)

    examples_text = ""

    for _, row in negative_examples.iterrows():
        examples_text += f"- {row['clean_text']}\n"

    prompt = f"""
You are analysing customer feedback for a business.

Dataset size:
{total} feedback records

Sentiment distribution:
{sentiment_counts}

Category distribution:
{category_counts}

Top keywords:
{top_keywords}

Examples of negative feedback:
{examples_text}

Write a clear business summary with:
1. Main customer issues
2. What customers are happy about
3. Biggest risk areas
4. Recommended business actions
"""

    return prompt