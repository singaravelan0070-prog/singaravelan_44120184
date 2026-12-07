import json
import os
import re
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="ReviewMiner AI",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

REQUIRED_COLUMNS = ["review_id", "app_version", "stars", "review_date", "review_text", "device"]
CATEGORIES = ["Bug", "Feature Request", "Praise", "Other"]
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
  --rm-bg: #f5f7fb;
  --rm-card: #ffffff;
  --rm-ink: #172033;
  --rm-muted: #68758b;
  --rm-line: #e7ebf2;
  --rm-primary: #4f46e5;
  --rm-primary-soft: #eef2ff;
  --rm-teal: #0f9f9a;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--rm-bg); color: var(--rm-ink); }
[data-testid="stHeader"] { background: rgba(245,247,251,.88); }
.block-container { max-width: 1440px; padding-top: 1.4rem; padding-bottom: 3rem; }
h1, h2, h3 { font-family: 'Manrope', sans-serif; color: var(--rm-ink); letter-spacing: -.035em; }
h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; font-weight: 800 !important; }
h2 { font-size: 1.45rem !important; font-weight: 800 !important; }
h3 { font-size: 1.08rem !important; font-weight: 700 !important; }
p, label, span { color: inherit; }
[data-testid="stSidebar"] { background: #111827; }
[data-testid="stSidebar"] * { color: #e5e7eb !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #cbd5e1 !important; }
[data-testid="stSidebar"] [data-testid="stTextInput"] input { background: #1f2937; color: white; border: 1px solid #374151; }
[data-testid="stMetric"] {
  background: var(--rm-card); border: 1px solid var(--rm-line);
  border-radius: 16px; padding: 17px 18px; box-shadow: 0 4px 18px rgba(15,23,42,.035);
}
[data-testid="stMetricLabel"] { color: var(--rm-muted) !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: var(--rm-ink) !important; font-family: 'Manrope', sans-serif; font-weight: 800; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--rm-card); border: 1px solid var(--rm-line); border-radius: 16px;
}
.stButton > button, .stDownloadButton > button {
  border-radius: 10px; min-height: 2.7rem; font-weight: 700;
  border: 1px solid #dfe4ee; transition: all .18s ease;
}
.stButton > button[kind="primary"] {
  background: var(--rm-primary); border-color: var(--rm-primary); color: white;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--rm-primary); color: var(--rm-primary); transform: translateY(-1px);
}
.stButton > button[kind="primary"]:hover { color: white; background: #4338ca; }
[data-testid="stFileUploader"] {
  background: white; border: 1.5px dashed #c7d2fe; border-radius: 16px; padding: 12px;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--rm-line); border-radius: 12px; overflow: hidden;
}
hr { border-color: var(--rm-line); }
.rm-hero {
  background: linear-gradient(120deg, #171b3b 0%, #292b67 55%, #155e75 100%);
  border-radius: 22px; padding: 28px 30px; color: white; margin: 0 0 22px 0;
  box-shadow: 0 14px 36px rgba(35,39,95,.16);
}
.rm-hero * { color: white !important; }
.rm-eyebrow { font-size: .75rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; opacity: .78; }
.rm-hero-title { font-family: 'Manrope', sans-serif; font-size: 2rem; line-height: 1.15; font-weight: 800; margin: 8px 0; }
.rm-hero-copy { max-width: 760px; color: #dbeafe !important; font-size: .98rem; }
.rm-pill {
  display: inline-block; border: 1px solid rgba(255,255,255,.28); color: white;
  border-radius: 999px; padding: 6px 11px; font-size: .75rem; margin: 12px 6px 0 0;
  background: rgba(255,255,255,.08);
}
.rm-section-note { color: var(--rm-muted); margin-top: -8px; margin-bottom: 14px; font-size: .92rem; }
.rm-panel-title { font-family: 'Manrope', sans-serif; font-size: 1.05rem; font-weight: 800; }
div[data-testid="stAlert"] { border-radius: 12px; }
</style>
""", unsafe_allow_html=True)


def clean_text(value):
    """Remove simple username-like handles and normalize whitespace."""
    text = str(value or "")
    text = re.sub(r"(?<!\w)@[A-Za-z0-9_.-]{2,}", "[user]", text)
    text = re.sub(r"\b(?:username|user name)\s*[:=]\s*\S+", "username: [redacted]", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def validate_and_prepare(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"
    if df.empty:
        return None, "The uploaded CSV contains no rows."
    data = df[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        data[col] = data[col].fillna("")
    data["review_id"] = data["review_id"].astype(str).str.strip()
    data["app_version"] = data["app_version"].astype(str).str.strip()
    data["device"] = data["device"].astype(str).str.strip().str.title()
    data["review_text"] = data["review_text"].map(clean_text)
    data["stars"] = pd.to_numeric(data["stars"], errors="coerce")
    data["review_date"] = pd.to_datetime(data["review_date"], errors="coerce")
    if data["review_id"].eq("").any():
        return None, "Every review must have a non-empty review_id."
    if data["review_id"].duplicated().any():
        return None, "review_id values must be unique. Please remove duplicate IDs."
    if data["stars"].isna().any() or not data["stars"].between(1, 5).all():
        return None, "The stars column must contain numeric values from 1 to 5."
    if data["review_text"].eq("").any():
        return None, "Review text cannot be empty."
    if data["review_date"].isna().any():
        return None, "Some review_date values could not be parsed. Use dates such as 2026-01-31."
    if data["device"].eq("").any():
        return None, "Device values cannot be empty."
    return data, None


def groq_client():
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    key = key or os.getenv("GROQ_API_KEY", "")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to .env locally or Streamlit app Secrets after deployment.")
    return Groq(api_key=key)


def call_json(client, system_prompt, user_prompt, model):
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The AI returned an empty response.")
    return json.loads(content)


CLASSIFY_SYSTEM = """You analyze app-store reviews for a product team.
Return valid JSON only. Do not invent reviews or review IDs.
For every supplied review return exactly one classification:
Bug, Feature Request, Praise, or Other.
A review may mention multiple requests. Create a separate item for each distinct actionable request in that review.
Use a short, stable item_key and concise backlog_title for each actionable item. Similar requests must use the same item_key and title.
For Praise and Other, use an empty items array.
Do not include counts. Counts are calculated from review IDs by the application.
Output schema: {"results":[{"review_id":"...","category":"Bug","items":[{"item_key":"...","backlog_title":"...","request_summary":"..."}]}]}
If a review is in another language, classify based on its meaning. If uncertain, use Other."""

STORY_SYSTEM = """Write concise product user stories from backlog items.
Return valid JSON only using this schema:
{"stories":[{"item_key":"...","user_story":"As a user, I want ... so that ..."}]}
Do not add unsupported functionality. Include one story for each supplied item."""

SENTIMENT_SYSTEM = """You are a sentiment analysis engine for app-store reviews.
Analyze the sentiment expressed in the review_text ONLY. Do not use the star rating,
app version, device, or assumptions about the customer to decide sentiment.
Return valid JSON only. Return exactly one result for every supplied review_id.
Allowed sentiment values: Positive, Negative, Neutral.
score must be a number from -1.0 (strongly negative) to 1.0 (strongly positive).
confidence must be a number from 0.0 to 1.0.
Give a short explanation grounded in the review text, maximum 18 words.
Mixed feedback should be classified by its overall expressed sentiment; use Neutral
when there is no clear positive or negative sentiment.
Output schema:
{"results":[{"review_id":"REV-0001","sentiment":"Negative","score":-0.8,"confidence":0.94,"explanation":"The reviewer reports repeated payment failures."}]}"""


def analyze_reviews(data, model, batch_size=20):
    client = groq_client()
    records = []
    total = len(data)
    progress = st.progress(0, text="Preparing reviews for AI analysis...")
    for start in range(0, total, batch_size):
        batch = data.iloc[start:start + batch_size]
        compact_rows = [
            {"review_id": row.review_id, "stars": int(row.stars), "app_version": row.app_version,
             "device": row.device, "review_text": row.review_text[:1200]}
            for row in batch.itertuples(index=False)
        ]
        payload = {"reviews": compact_rows}
        result = call_json(
            client, CLASSIFY_SYSTEM,
            "Analyze these reviews. Return one result for every review_id.\n" + json.dumps(payload, ensure_ascii=False),
            model,
        )
        returned = result.get("results", [])
        expected_ids = set(batch["review_id"])
        seen = set()
        for item in returned:
            rid = str(item.get("review_id", "")).strip()
            if rid not in expected_ids or rid in seen:
                continue
            seen.add(rid)
            category = item.get("category", "Other")
            if category not in CATEGORIES:
                category = "Other"
            items = item.get("items", []) if isinstance(item.get("items", []), list) else []
            if category not in ["Bug", "Feature Request"]:
                items = []
            # A review may create multiple actionable backlog assignments.
            valid_assignment_count = 0
            for request in items:
                key = re.sub(r"[^a-z0-9_-]+", "-", str(request.get("item_key", "")).lower()).strip("-")[:60]
                title = clean_text(request.get("backlog_title", ""))[:100]
                summary = clean_text(request.get("request_summary", ""))[:300]
                if key and title:
                    records.append({
                        "review_id": rid, "category": category, "item_key": key,
                        "backlog_title": title, "request_summary": summary
                    })
                    valid_assignment_count += 1
            # Keep category even when there is no valid backlog assignment.
            if valid_assignment_count == 0:
                records.append({
                    "review_id": rid, "category": category, "item_key": "",
                    "backlog_title": "", "request_summary": ""
                })
        # Missing/invalid model rows are retained as Other instead of silently disappearing.
        for rid in expected_ids - seen:
            records.append({
                "review_id": rid, "category": "Other", "item_key": "",
                "backlog_title": "", "request_summary": ""
            })
        progress.progress(min((start + len(batch)) / total, 1.0),
                          text=f"Analyzed {min(start + len(batch), total)} of {total} reviews")
    progress.empty()
    return pd.DataFrame(records)


def analyze_sentiment(data, model, batch_size=20):
    """Run Groq sentiment analysis in batches and retain one row per review."""
    client = groq_client()
    rows = []
    total = len(data)
    progress = st.progress(0, text="Preparing reviews for sentiment analysis...")
    allowed = {"Positive", "Negative", "Neutral"}

    for start in range(0, total, batch_size):
        batch = data.iloc[start:start + batch_size]
        compact_rows = [
            {"review_id": row.review_id, "review_text": row.review_text[:1200]}
            for row in batch.itertuples(index=False)
        ]
        result = call_json(
            client,
            SENTIMENT_SYSTEM,
            "Analyze the sentiment of these review texts. Return one result per review_id.\n"
            + json.dumps({"reviews": compact_rows}, ensure_ascii=False),
            model,
        )
        returned = result.get("results", [])
        by_id = {}
        for item in returned:
            rid = str(item.get("review_id", "")).strip()
            if rid in set(batch["review_id"]) and rid not in by_id:
                by_id[rid] = item

        for row in batch.itertuples(index=False):
            item = by_id.get(row.review_id, {})
            sentiment = str(item.get("sentiment", "Neutral")).title()
            if sentiment not in allowed:
                sentiment = "Neutral"
            try:
                score = max(-1.0, min(1.0, float(item.get("score", 0))))
            except (TypeError, ValueError):
                score = 0.0
            try:
                confidence = max(0.0, min(1.0, float(item.get("confidence", 0))))
            except (TypeError, ValueError):
                confidence = 0.0
            explanation = clean_text(item.get("explanation", ""))[:240]
            rows.append({
                "review_id": row.review_id,
                "sentiment": sentiment,
                "sentiment_score": score,
                "confidence": confidence,
                "explanation": explanation,
            })

        progress.progress(
            min((start + len(batch)) / total, 1.0),
            text=f"Analyzed sentiment for {min(start + len(batch), total)} of {total} reviews",
        )

    progress.empty()
    return pd.DataFrame(rows)


def build_backlog(data, assignments):
    if assignments.empty:
        return pd.DataFrame()
    actionable = assignments[assignments["item_key"].ne("")].copy()
    if actionable.empty:
        return pd.DataFrame()
    # Join metadata and count distinct review IDs with pandas, never from LLM output.
    enriched = actionable.merge(data, on="review_id", how="inner")
    grouped = enriched.groupby(["item_key", "backlog_title"], dropna=False)
    backlog = grouped.agg(
        request_count=("review_id", "nunique"),
        review_ids=("review_id", lambda x: sorted(set(x))),
        request_summaries=("request_summary", lambda x: " | ".join(sorted(set(v for v in x if v))[:3])),
        avg_stars=("stars", "mean"),
        versions=("app_version", lambda x: ", ".join(sorted(set(x)))),
        devices=("device", lambda x: ", ".join(sorted(set(x)))),
    ).reset_index()
    version_split = enriched.pivot_table(
        index=["item_key", "backlog_title"], columns="app_version",
        values="review_id", aggfunc=pd.Series.nunique, fill_value=0
    )
    device_split = enriched.pivot_table(
        index=["item_key", "backlog_title"], columns="device",
        values="review_id", aggfunc=pd.Series.nunique, fill_value=0
    )
    for col in version_split.columns:
        version_split.rename(columns={col: f"version_{col}"}, inplace=True)
    for col in device_split.columns:
        device_split.rename(columns={col: f"device_{col}"}, inplace=True)
    backlog = backlog.merge(version_split.reset_index(), on=["item_key", "backlog_title"], how="left")
    backlog = backlog.merge(device_split.reset_index(), on=["item_key", "backlog_title"], how="left")
    backlog = backlog.sort_values(["request_count", "backlog_title"], ascending=[False, True]).reset_index(drop=True)
    backlog.insert(0, "priority_rank", range(1, len(backlog) + 1))
    return backlog


def generate_stories(backlog, model):
    top = backlog.head(5)
    if top.empty:
        return {}
    client = groq_client()
    items = [{"item_key": r.item_key, "title": r.backlog_title,
              "request_summary": r.request_summaries}
             for r in top.itertuples(index=False)]
    result = call_json(client, STORY_SYSTEM, json.dumps({"items": items}, ensure_ascii=False), model)
    return {x.get("item_key"): x.get("user_story", "") for x in result.get("stories", [])}


def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


st.markdown("""
<div class="rm-hero">
  <div class="rm-eyebrow">PRODUCT INTELLIGENCE · AI REVIEW ANALYTICS</div>
  <div class="rm-hero-title">ReviewMiner AI</div>
  <div class="rm-hero-copy">Turn customer feedback into clear product signals. Analyze sentiment, uncover recurring issues, and prioritize feature requests with Groq-powered AI.</div>
  <span class="rm-pill">✦ Groq-powered insights</span>
  <span class="rm-pill">◈ Sentiment intelligence</span>
  <span class="rm-pill">↗ Prioritized backlog</span>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ◈ ReviewMiner")
    st.caption("PRODUCT INTELLIGENCE WORKSPACE")
    st.markdown("---")
    st.markdown("### AI configuration")
    model = st.text_input("Groq model ID", value=DEFAULT_MODEL, help="Use a model ID available to your Groq account.")
    st.caption("API credentials are read from .env or Streamlit Secrets.")
    st.markdown("---")
    st.markdown("### Your workflow")
    st.markdown("**01**  Upload customer reviews")
    st.markdown("**02**  Validate and inspect data")
    st.markdown("**03**  Run AI sentiment analysis")
    st.markdown("**04**  Mine issues and feature requests")
    st.markdown("**05**  Prioritize and export insights")
    st.markdown("---")
    st.caption("ReviewMiner AI · Decision support for product teams")

st.markdown("## 01 · Import customer feedback")
st.markdown('<div class="rm-section-note">Upload a CSV export to begin. We validate the schema before any AI processing.</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Choose your app reviews CSV", type=["csv"])
if uploaded is None:
    sample_path = Path(__file__).parent / "data" / "app_reviews.csv"
    if sample_path.exists():
        st.info("Upload your own CSV or use the sample dataset included with this project.")
        if st.button("Load included sample dataset"):
            st.session_state["sample_data"] = pd.read_csv(sample_path)
    if "sample_data" in st.session_state:
        raw = st.session_state["sample_data"]
    else:
        st.markdown("**Required columns:** `review_id`, `app_version`, `stars`, `review_date`, `review_text`, `device`")
        st.stop()
else:
    try:
        raw = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()

data, error = validate_and_prepare(raw)
if error:
    st.error(error)
    st.stop()

st.success(f"Dataset validated successfully · {len(data):,} reviews ready for analysis.")
with st.expander("Preview uploaded reviews", expanded=True):
    st.dataframe(data, use_container_width=True, hide_index=True)

st.markdown("## 02 · Feedback overview")
st.markdown('<div class="rm-section-note">A quick snapshot of review volume, rating quality, app versions, and device coverage.</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total reviews", f"{len(data):,}")
c2.metric("Average rating", f"{data['stars'].mean():.2f} / 5")
c3.metric("App versions", data["app_version"].nunique())
c4.metric("Devices", data["device"].nunique())

version_avg = data.groupby("app_version", as_index=False)["stars"].mean().sort_values("app_version")
fig = px.bar(version_avg, x="app_version", y="stars", title="Average stars by app version",
             labels={"app_version": "App version", "stars": "Average stars"}, range_y=[0, 5])
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.markdown("## 03 · Sentiment intelligence")
st.markdown('<div class="rm-section-note">Understand how customers feel from the words they write. Sentiment is inferred from review text, not star ratings.</div>', unsafe_allow_html=True)
st.caption("Groq analyzes review text only (not star ratings) and labels each review Positive, Negative, or Neutral.")
if st.button("💬 Analyze review sentiment with Groq", type="primary", use_container_width=True):
    try:
        with st.spinner("Analyzing sentiment in review batches..."):
            sentiment_df = analyze_sentiment(data, model)
            st.session_state["sentiment_results"] = sentiment_df
            st.session_state["sentiment_data_ids"] = tuple(data["review_id"].tolist())
    except Exception as exc:
        st.error(f"Sentiment analysis failed: {exc}")
        st.info("Check the Groq API key, selected model, network connection and account limits.")

same_sentiment_dataset = st.session_state.get("sentiment_data_ids") == tuple(data["review_id"].tolist())
if "sentiment_results" in st.session_state and same_sentiment_dataset:
    sentiment_df = st.session_state["sentiment_results"]
    sentiment_counts = sentiment_df["sentiment"].value_counts().reindex(
        ["Positive", "Neutral", "Negative"], fill_value=0
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Positive reviews", int(sentiment_counts["Positive"]))
    m2.metric("Neutral reviews", int(sentiment_counts["Neutral"]))
    m3.metric("Negative reviews", int(sentiment_counts["Negative"]))
    m4.metric("Average confidence", f"{sentiment_df['confidence'].mean():.0%}")

    chart_data = sentiment_counts.rename_axis("Sentiment").reset_index(name="Reviews")
    st.plotly_chart(
        px.pie(chart_data, names="Sentiment", values="Reviews", hole=0.45,
               title="Customer review sentiment distribution"),
        use_container_width=True,
    )
    sentiment_audit = data[["review_id", "stars", "review_text"]].merge(
        sentiment_df, on="review_id", how="left"
    )
    st.dataframe(sentiment_audit, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download sentiment analysis CSV",
        data=csv_bytes(sentiment_audit),
        file_name="review_sentiment_analysis.csv",
        mime="text/csv",
    )

st.divider()
st.markdown("## 04 · Review mining")
st.markdown('<div class="rm-section-note">Group recurring bugs and feature requests into a product-ready backlog.</div>', unsafe_allow_html=True)
st.caption("Only review IDs and the fields needed for classification are sent to Groq. Usernames are redacted before analysis.")
if st.button("🚀 Analyze reviews with Groq", type="primary", use_container_width=True):
    try:
        with st.spinner("Classifying reviews and grouping actionable requests..."):
            assignments = analyze_reviews(data, model)
            backlog = build_backlog(data, assignments)
            st.session_state["assignments"] = assignments
            st.session_state["backlog"] = backlog
            st.session_state["analysis_data_ids"] = tuple(data["review_id"].tolist())
            st.session_state.pop("stories", None)
    except Exception as exc:
        st.error(f"AI analysis failed: {exc}")
        st.info("Check your API key, model name, internet connection and Groq account limits, then try again.")

same_dataset = st.session_state.get("analysis_data_ids") == tuple(data["review_id"].tolist())
if "assignments" in st.session_state and same_dataset:
    assignments = st.session_state["assignments"]
    backlog = st.session_state["backlog"]
    st.markdown("### Classification results")
    cats = assignments.drop_duplicates("review_id").groupby("category").size().reindex(CATEGORIES, fill_value=0).reset_index(name="reviews")
    st.plotly_chart(px.pie(cats, names="category", values="reviews", title="Review categories"), use_container_width=True)

    st.markdown("### Prioritized product backlog")
    if backlog.empty:
        st.warning("No actionable Bug or Feature Request clusters were returned. Try reviewing the input language or rerunning the analysis.")
    else:
        display_cols = ["priority_rank", "backlog_title", "request_count", "avg_stars", "versions", "devices"]
        st.dataframe(backlog[display_cols].rename(columns={
            "priority_rank": "Rank", "backlog_title": "Backlog item",
            "request_count": "Request count", "avg_stars": "Average stars",
            "versions": "App versions", "devices": "Devices"
        }), use_container_width=True, hide_index=True)
        st.caption("Request count = distinct review IDs assigned to the backlog item, calculated with Pandas.")
        st.download_button("⬇️ Download backlog CSV", data=csv_bytes(backlog),
                           file_name="prioritized_backlog.csv", mime="text/csv")

        st.markdown("### Top 5 user stories")
        if st.button("Generate user stories for top 5"):
            try:
                with st.spinner("Writing user stories..."):
                    st.session_state["stories"] = generate_stories(backlog, model)
            except Exception as exc:
                st.error(f"Could not generate user stories: {exc}")
        for row in backlog.head(5).itertuples(index=False):
            story = st.session_state.get("stories", {}).get(row.item_key, "")
            with st.container(border=True):
                st.markdown(f"**#{row.priority_rank} · {row.backlog_title}**")
                st.write(f"Requests: **{row.request_count}**")
                st.write(story or "Select Generate user stories for top 5 to create this story.")

        with st.expander("Version and device breakdown"):
            split_cols = [c for c in backlog.columns if c.startswith("version_") or c.startswith("device_")]
            st.dataframe(backlog[["backlog_title", "request_count"] + split_cols],
                         use_container_width=True, hide_index=True)
    with st.expander("Review-level AI assignments (audit view)"):
        audit = assignments.merge(data[["review_id", "app_version", "device", "stars"]], on="review_id", how="left")
        st.dataframe(audit, use_container_width=True, hide_index=True)
        st.download_button("Download review assignments", csv_bytes(audit),
                           "review_assignments.csv", "text/csv")
else:
    st.info("Run AI analysis to create the classification summary and prioritized backlog.")

st.divider()
st.caption("REVIEWMINER AI  ·  Built with Python, Streamlit, Pandas, Plotly and Groq  ·  AI output is decision support; review recommendations before roadmap adoption.")
