import streamlit as st
from graphs import generate_graphs
from satisfactiongraphs import generate_graphs as satisfaction_graphs
from decision_tree import generate_tree
from apriori_analysis import generate_apriori
from sentiment_analysis import display_sentiment_analysis   # ✅ Updated import

import pandas as pd
import matplotlib.pyplot as plt

# --- Page setup ---
st.set_page_config(page_title="🏠 Housing EDA Dashboard", layout="wide")

# --- Custom styling ---
st.markdown(
    """
    <style>
    h1, h2, h3, h4 {
        color: #1F3C88;
    }
    .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
    }
    .card {
        background-color: #F9F9F9;
        padding: 20px 25px;
        border-radius: 12px;
        box-shadow: 0px 3px 10px rgba(0,0,0,0.08);
        margin-bottom: 20px;
    }
    .highlight {
        background: linear-gradient(90deg, #2C3E50, #4CA1AF);
        color: white;
        padding: 8px 14px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    .pos-box {
        background-color: #e8f5e9;
        border-left: 6px solid #4CAF50;
        padding: 10px;
        border-radius: 6px;
    }
    .neg-box {
        background-color: #ffebee;
        border-left: 6px solid #f44336;
        padding: 10px;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🏠 Housing Data Analysis Dashboard")

# --- Sidebar selection ---
section = st.sidebar.selectbox(
    "Select Section:",
    ["Overview", "Housing Graphs", "Satisfaction Graphs", "Decision Tree", "Apriori Analysis","Sentiment Analysis"]
)

# ===================== OVERVIEW SECTION =====================
if section == "Overview":
    st.markdown("<div class='highlight'>📘 PROJECT OVERVIEW</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class='card'>
        <h3>“Decoding how homes shape our comfort, identity, and everyday living.”</h3>
        <p style="font-size:16px; line-height:1.6; text-align:justify;">
        Housing is more than a physical shelter — it is a reflection of lifestyle, comfort, affordability, urban pressure, and emotional belonging.  
        Our project aims to understand how people experience their homes, how satisfaction varies based on living conditions, what patterns exist between ownership and house type, 
        and what combinations of factors are most influential in residential decisions.  
        By studying the responses collected, this dashboard seeks to bridge the gap between data and human living behaviours, turning raw survey information into meaningful insights 
        about the way people choose, value, and adapt to their homes.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<div class='highlight'>🧹 DATA PREPROCESSING & TRANSFORMATION</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='card'>
        <p style="font-size:16px; line-height:1.6; text-align:justify;">
        Before analysis, the input dataset underwent essential refinement steps to ensure meaningful and reliable results.  
        Garbage text responses in the column <b>“reason for staying away from native place”</b> were removed and standardised.  
        Missing or unanswered survey inputs were filled with <b>“NA”</b> where appropriate.  
        Certain columns — especially <b>house price</b> — required conversion from semi-text formats into clean, numerical integer values so they could be used inside machine learning and statistical models.  
        <b>BHK information</b> was also transformed into structured numeric form for consistency.  
        These preprocessing decisions ensured that the data became uniform, business-friendly, and modelling-ready.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<div class='highlight'>📊 ANALYSIS, MODELLING & KEY INSIGHTS</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='card'>
        <p style="font-size:16px; line-height:1.6; text-align:justify;">
        Our analysis moved in three strong directions:
        </p>
        <ul style="font-size:16px; line-height:1.6;">
            <li><b>Visual descriptive analytics</b> to understand emotional and structural trends in living.</li>
            <li><b>Association pattern discovery</b> using Apriori mining to reveal relationships between ownership, housing type, parking, etc.</li>
            <li><b>Predictive classification</b> via Decision Tree models for labelled data insights.</li>
        </ul>
        <p style="font-size:16px; line-height:1.6; text-align:justify;">
        The results collectively highlight how residential comfort is influenced not only by physical structure, but by belongingness, stability, and socio-economic context.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --- 📥 Dataset Download Section ---
    st.markdown("<div class='highlight'>📂 DOWNLOAD PROJECT DATASET</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='card'>
        <p style="font-size:16px; line-height:1.6;">
        You can download the cleaned dataset used for this analysis below:
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:
        file_path = "Housing Data Analysis Final.csv"
        df = pd.read_csv(file_path)
        st.download_button(
            label="📥 Click to Download Dataset",
            data=df.to_csv(index=False).encode('utf-8'),
            file_name="Housing_Data_Analysis_Final.csv",
            mime="text/csv"
        )
        st.success("✅ Dataset ready for download!")
    except Exception as e:
        st.error(f"⚠️ Unable to load dataset: {e}")

# ===================== HOUSING GRAPHS =====================
elif section == "Housing Graphs":
    st.subheader("📊 Housing Graphs")
    with st.spinner("Generating housing graphs..."):
        figs = generate_graphs()
    st.success("✅ Graphs loaded successfully!")

    num_cols = 2
    for i in range(0, len(figs), num_cols):
        cols = st.columns(num_cols)
        for j in range(num_cols):
            if i + j < len(figs):
                with cols[j]:
                    st.pyplot(figs[i + j], use_container_width=True)
                    st.markdown("---")

# ===================== SATISFACTION GRAPHS =====================
elif section == "Satisfaction Graphs":
    st.subheader("😊 Satisfaction Graphs")
    with st.spinner("Generating satisfaction graphs..."):
        figs = satisfaction_graphs()
    st.success("✅ Graphs loaded successfully!")

    num_cols = 2
    for i in range(0, len(figs), num_cols):
        cols = st.columns(num_cols)
        for j in range(num_cols):
            if i + j < len(figs):
                with cols[j]:
                    st.pyplot(figs[i + j], use_container_width=True)
                    st.markdown("---")

# ===================== DECISION TREE =====================
elif section == "Decision Tree":
    st.subheader("🌳 Decision Tree Visualization")
    with st.spinner("Building decision tree..."):
        tree_fig = generate_tree()
    st.success("✅ Decision tree generated successfully!")
    st.pyplot(tree_fig, use_container_width=True)

# ===================== APRIORI ANALYSIS =====================
elif section == "Apriori Analysis":
    st.subheader("🧩 Apriori Association Rules")
    with st.spinner("Running Apriori Algorithm..."):
        fig, itemsets, rules = generate_apriori()
    st.success("✅ Apriori Analysis Completed!")
    plt.close('all')
    st.pyplot(fig, use_container_width=True)
    st.markdown("### 📦 Top 10 Frequent Itemsets")
    st.dataframe(itemsets, use_container_width=True)
    st.markdown("### 🔗 Top 10 Association Rules (by Lift)")
    st.dataframe(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']], use_container_width=True)

# ===================== SENTIMENT ANALYSIS =====================
elif section == "Sentiment Analysis":
    display_sentiment_analysis()

