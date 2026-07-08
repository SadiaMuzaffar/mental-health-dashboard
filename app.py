import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv
import os
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="Mental Health Trend Dashboard",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Public Mental Health Trend Dashboard")
st.markdown("*Analyze mental health survey data and generate policy reports*")

# ─── Sentiment Classifier ───────────────────────────────────────────────────

DISTRESS_KEYWORDS = [
    "depressed", "anxious", "stress", "burnout", "overwhelmed",
    "hopeless", "lonely", "panic", "crisis", "suicidal", "exhausted",
    "worthless", "helpless", "fear", "nervous", "worried"
]

POSITIVE_KEYWORDS = [
    "happy", "well", "good", "supported", "better", "healthy",
    "positive", "comfortable", "fine", "okay", "confident", "hopeful"
]

def classify_sentiment(text):
    if pd.isna(text) or str(text).strip() == "":
        return "Neutral"
    text_lower = str(text).lower()
    distress_score = sum(1 for word in DISTRESS_KEYWORDS if word in text_lower)
    positive_score = sum(1 for word in POSITIVE_KEYWORDS if word in text_lower)
    if distress_score > positive_score:
        return "Distress"
    elif positive_score > distress_score:
        return "Positive"
    else:
        return "Neutral"

def analyze_dataset(df):
    """Run sentiment analysis on all text columns"""
    text_cols = df.select_dtypes(include="object").columns.tolist()
    if not text_cols:
        return df, []

    df["combined_text"] = df[text_cols].apply(
        lambda row: " ".join(row.dropna().astype(str)), axis=1
    )
    df["sentiment"] = df["combined_text"].apply(classify_sentiment)
    return df, text_cols

# ─── Groq Report Generator ───────────────────────────────────────────────────

def generate_report(sentiment_counts, total_records, distress_pct):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "❌ GROQ_API_KEY not found in .env file."

    try:
        client = Groq(api_key=api_key)
        prompt = f"""
You are a public health analyst. Generate a formal monthly mental health trend report 
suitable for submission to a health authority, based on the following data:

- Total survey responses analyzed: {total_records}
- Sentiment breakdown:
  - Distress indicators: {sentiment_counts.get('Distress', 0)} ({distress_pct:.1f}%)
  - Positive responses: {sentiment_counts.get('Positive', 0)}
  - Neutral responses: {sentiment_counts.get('Neutral', 0)}

Structure the report with these sections:
1. Executive Summary
2. Key Findings
3. Risk Assessment
4. Policy Recommendations
5. Conclusion

Keep it professional, concise, and evidence-based.
"""
        response = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"❌ Groq API Error: {str(e)}"

# ─── Sidebar Upload ──────────────────────────────────────────────────────────

st.sidebar.header("📂 Upload Data")
uploaded_files = st.sidebar.file_uploader(
    "Upload CSV files (batch supported)",
    type=["csv"],
    accept_multiple_files=True
)

# ─── Main Logic ──────────────────────────────────────────────────────────────

if not uploaded_files:
    st.info("👆 Upload one or more CSV files from the sidebar to get started.")
    st.markdown("**Expected:** Mental Health in Tech Survey CSV or similar datasets.")

else:
    # Load and combine all uploaded files
    all_dfs = []
    for file in uploaded_files:
        try:
            df = pd.read_csv(file)
            df["source_file"] = file.name
            all_dfs.append(df)
        except Exception as e:
            st.warning(f"Could not read {file.name}: {e}")

    if not all_dfs:
        st.error("No valid CSV files found.")
        st.stop()

    combined_df = pd.concat(all_dfs, ignore_index=True)

    if combined_df.empty:
        st.error("Dataset is empty. Please upload a valid file.")
        st.stop()

    st.success(f"✅ Loaded {len(combined_df)} records from {len(uploaded_files)} file(s)")

    # Run analysis
    analyzed_df, text_cols = analyze_dataset(combined_df.copy())

    # ─── Tabs ────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📊 Sentiment Overview", "📈 Trend Visualizations", "📄 Policy Report"])

    # Tab 1: Overview
    with tab1:
        st.subheader("Sentiment Distribution")

        sentiment_counts = analyzed_df["sentiment"].value_counts().to_dict()
        total = len(analyzed_df)
        distress_pct = (sentiment_counts.get("Distress", 0) / total) * 100

        col1, col2, col3 = st.columns(3)
        col1.metric("😰 Distress", sentiment_counts.get("Distress", 0), f"{distress_pct:.1f}%")
        col2.metric("😊 Positive", sentiment_counts.get("Positive", 0))
        col3.metric("😐 Neutral", sentiment_counts.get("Neutral", 0))

        fig_pie = px.pie(
            values=list(sentiment_counts.values()),
            names=list(sentiment_counts.keys()),
            color=list(sentiment_counts.keys()),
            color_discrete_map={"Distress": "#ef4444", "Positive": "#22c55e", "Neutral": "#94a3b8"},
            title="Overall Sentiment Breakdown"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        st.subheader("Sample Analyzed Data")
        st.dataframe(analyzed_df[["combined_text", "sentiment"]].head(20), use_container_width=True)

    # Tab 2: Visualizations
    with tab2:
        st.subheader("Sentiment Trend Visualizations")

        # Bar chart
        fig_bar = px.bar(
            x=list(sentiment_counts.keys()),
            y=list(sentiment_counts.values()),
            color=list(sentiment_counts.keys()),
            color_discrete_map={"Distress": "#ef4444", "Positive": "#22c55e", "Neutral": "#94a3b8"},
            labels={"x": "Sentiment", "y": "Count"},
            title="Sentiment Count by Category"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # Per file breakdown if multiple files
        if len(uploaded_files) > 1:
            st.subheader("Sentiment by Source File")
            file_sentiment = analyzed_df.groupby(["source_file", "sentiment"]).size().reset_index(name="count")
            fig_grouped = px.bar(
                file_sentiment,
                x="source_file",
                y="count",
                color="sentiment",
                color_discrete_map={"Distress": "#ef4444", "Positive": "#22c55e", "Neutral": "#94a3b8"},
                barmode="group",
                title="Sentiment Breakdown per File"
            )
            st.plotly_chart(fig_grouped, use_container_width=True)

        # Distress gauge
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=distress_pct,
            title={"text": "Distress Level (%)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#ef4444"},
                "steps": [
                    {"range": [0, 30], "color": "#dcfce7"},
                    {"range": [30, 60], "color": "#fef9c3"},
                    {"range": [60, 100], "color": "#fee2e2"},
                ]
            }
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)

    # Tab 3: Report
    with tab3:
        st.subheader("📄 Monthly Public Health Trend Report")
        st.markdown("Generated using Groq AI based on your dataset sentiment analysis.")

        if st.button("🚀 Generate Report", type="primary"):
            with st.spinner("Generating report via Groq AI..."):
                report = generate_report(sentiment_counts, total, distress_pct)
            st.markdown("---")
            st.markdown(report)
            st.download_button(
                label="⬇️ Download Report",
                data=report,
                file_name="mental_health_report.txt",
                mime="text/plain"
            )