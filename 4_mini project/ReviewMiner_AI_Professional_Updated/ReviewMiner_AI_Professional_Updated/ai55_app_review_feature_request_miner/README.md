# AI-55 — App Review Feature-Request Miner

A Streamlit application that analyzes app-store reviews with the Groq API, classifies feedback, groups actionable bugs and feature requests, and creates a prioritized product backlog.

## Problem statement

Product teams receive large volumes of app-store reviews. Manually identifying repeated bugs and feature requests is slow. This project turns reviews into categorized feedback and a backlog ranked by the number of distinct reviews assigned to each item.

## Dataset

`data/app_reviews.csv` contains 180 synthetic sample reviews. It includes the required columns:

- `review_id`: unique review identifier
- `app_version`: app version
- `stars`: rating from 1 to 5
- `review_date`: review date
- `review_text`: review content
- `device`: Android or iOS

You may replace it with a public or synthetic dataset. Do not upload real personal or confidential data.

## Features

- CSV upload, preview, and required-column validation
- Average star rating by app version using Pandas
- Groq classification: Bug, Feature Request, Praise, or Other
- AI grouping of similar actionable requests into backlog items
- User stories for the top five backlog items
- Backlog ranked by verified request count, with app-version and device splits
- CSV download for backlog and review-level audit assignments

## AI workflow

1. The app validates the CSV and redacts simple username-like handles.
2. It sends small batches containing only the fields needed by the classification prompt.
3. Groq returns a category and zero or more actionable backlog assignments for each review.
4. The app stores the review IDs assigned to each backlog item.
5. Pandas joins the assignments to the source dataset and calculates distinct review counts, version/device splits, and average stars.
6. Groq writes user stories for the top five items.

### Critical count rule

Backlog request counts are calculated with Pandas using the number of distinct `review_id` values assigned to each cluster. Counts are never accepted from the LLM. A single review can contribute to multiple different requested features, but is counted only once within a given backlog item.

## Prompts

Prompts are stored in `prompts/` and are also embedded in `app.py` for runtime use:
- `classification_and_clustering.txt`
- `user_stories.txt`

## Model

Suggested model setting: `openai/gpt-oss-120b`. Confirm that this model is available to your Groq account; model availability can change.

## Run locally on Windows

### 1. Open the project folder in VS Code

Open a terminal in the project root.

### 2. Create and activate a virtual environment

```powershell
py -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the API key

Copy `.env.example` to `.env` and replace the placeholder with your Groq API key:

```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit `.env` or expose your API key in screenshots or source code.

### 5. Start Streamlit

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. In Streamlit Community Cloud, create an app and select the repository, branch, and `app.py`.
3. Open the app's Secrets settings.
4. Add:

```toml
GROQ_API_KEY = "your_actual_key"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

5. Deploy and test with `data/app_reviews.csv`.

## Testing

See `test-log.md`. Run at least ten tests, record real pass/fail outcomes, inspect three clusters manually, and document one prompt change followed by a re-test. The included test log is a template and intentionally does not claim tests have passed.

## Responsible AI and limitations

- The app redacts simple username-like handles before analysis.
- Use synthetic or public data; do not upload personal or confidential data.
- AI grouping can be imperfect. Manually inspect clusters before using the backlog for product decisions.
- The username scrubber is basic and does not guarantee removal of every personal identifier.
- Groq model availability and API limits can change; configure a supported model in the sidebar or environment.

## Repository structure

```text
ai55-app-review-feature-request-miner/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── test-log.md
├── data/
│   └── app_reviews.csv
├── prompts/
│   ├── classification_and_clustering.txt
│   └── user_stories.txt
└── .streamlit/
    └── config.toml
```

## Assignment alignment

This project implements the functional and technical requirements in the AI-55 assignment brief. Before submission, verify the current Groq model, execute the test plan, inspect clusters, and add your live deployment URL to this README.
