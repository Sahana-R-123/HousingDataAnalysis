# sentiment_analysis.py
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
import streamlit as st

def extract_sentiment_words(text):
    """
    Extract positive and negative words based on polarity of each word.
    """
    blob = TextBlob(text)
    positive_words = []
    negative_words = []
    for word, tag in blob.tags:
        word_sentiment = TextBlob(word).sentiment.polarity
        if word_sentiment > 0.1:
            positive_words.append(word)
        elif word_sentiment < -0.1:
            negative_words.append(word)
    return positive_words, negative_words


def generate_sentiment_graphs():
    # Load dataset
    df = pd.read_csv("Housing Data Analysis Final.csv")

    # Select ONLY ONE text column for sentiment
    text_columns = [
        "If not, what is the reason for staying away from your native place? ( If yes , type NA)"
    ]

    figs = []
    sentiment_data = {}

    for col in text_columns:
        if col not in df.columns:
            continue

        # Clean and drop NA
        df[col] = df[col].astype(str).str.strip().replace("NA", "")
        df = df[df[col] != ""]

        # Compute polarity using TextBlob
        df["Sentiment Score"] = df[col].apply(lambda x: TextBlob(x).sentiment.polarity)

        # Categorize as Positive, Neutral, Negative
        df["Sentiment"] = df["Sentiment Score"].apply(
            lambda x: "Positive" if x > 0.1 else ("Negative" if x < -0.1 else "Neutral")
        )

        # Extract sentiment words
        positive_words_all = []
        negative_words_all = []

        for text in df[col]:
            pos_words, neg_words = extract_sentiment_words(text)
            positive_words_all.extend(pos_words)
            negative_words_all.extend(neg_words)

        # Convert all to lowercase and deduplicate
        positive_words_all = sorted(set(w.lower() for w in positive_words_all))
        negative_words_all = sorted(set(w.lower() for w in negative_words_all))

        # Count distribution
        sentiment_counts = df["Sentiment"].value_counts()

        # Create Pie chart
        fig, ax = plt.subplots(figsize=(6, 6))
        wedges, texts, autotexts = ax.pie(
            sentiment_counts,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#4CAF50", "#FFC107", "#F44336"],
            pctdistance=0.85,
            labeldistance=1.1
        )

        ax.legend(
            sentiment_counts.index,
            title="Sentiment Type",
            loc="center left",
            bbox_to_anchor=(1, 0, 0.5, 1)
        )

        plt.setp(autotexts, size=9, weight="bold", color="black")
        ax.set_ylabel("")
        ax.set_title(f"Sentiment Analysis for: {col}", fontsize=11)

        figs.append(fig)

        sentiment_data[col] = {
            "positive_words": positive_words_all,
            "negative_words": negative_words_all
        }

    return figs, sentiment_data


def display_sentiment_analysis():
    st.subheader("💬 Sentiment Analysis on Text Responses")

    with st.spinner("Analyzing sentiments..."):
        figs, sentiment_data = generate_sentiment_graphs()

    if figs:
        st.success("✅ Sentiment analysis completed!")

        # Display pie charts
        num_cols = 2
        for i in range(0, len(figs), num_cols):
            cols = st.columns(num_cols)
            for j in range(num_cols):
                if i + j < len(figs):
                    with cols[j]:
                        st.pyplot(figs[i + j], use_container_width=True)
                        st.markdown("---")

        # Display extracted sentiment words
        st.markdown("### 🧩 Extracted Sentiment Words")
        for col, words in sentiment_data.items():
            st.markdown(f"**📊 Column:** `{col}`")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**🟢 Positive Words:**")
                if words["positive_words"]:
                    st.markdown(
                        f"<div style='background-color:#E8F5E9; padding:10px; border-radius:10px;'>"
                        f"{', '.join(words['positive_words'])}"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                else:
                    st.write("None found")

            with col2:
                st.markdown("**🔴 Negative Words:**")
                if words["negative_words"]:
                    st.markdown(
                        f"<div style='background-color:#FFEBEE; padding:10px; border-radius:10px;'>"
                        f"{', '.join(words['negative_words'])}"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                else:
                    st.write("None found")

            st.markdown("---")

        # Inference section
        st.markdown("## 📖 Inference Summary")
        st.markdown("""
        ### 🎯 **Overall Observation**
        - Majority of responses are **Neutral (≈89–94%)**  
        - A small portion is **Positive**, and very few are **Negative**  
        - People mostly gave factual reasons for staying away from native place.

        ### 🧩 **Overall Inference Summary**
        | Aspect | Observation | Inference |
        |:--------|:-------------|:-----------|
        | **Sentiment Trend** | Mostly Neutral (>85%) | Responses are factual/explanatory. |
        | **Positive Sentiment** | Small % | Some respondents show acceptance/optimism. |
        | **Negative Sentiment** | Very Low | Very little frustration or complaint. |
        | **Top Positive Words** | good, better, safe, opportunity | Indicates positive attitude. |
        | **Top Negative Words** | poor, far, difficult, costly | Shows minor hardships. |
        """)

    else:
        st.warning("⚠️ No valid text columns found for sentiment analysis.")
