# School Analytics Dashboard

Streamlit app for the midterm project: descriptive analytics, predictive analytics (5-year projection)
and supervised models (Random Forest, Logistic Regression, Decision Tree, Categorical Naive Bayes)
on Public vs Private schools in the Philippines (2019-2024).

## Run
    python -m venv .venv
    .venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

## Files
- app.py        main page: sidebar, tabs, layout
- data_utils.py loading, validation, cleaning
- ml_utils.py   models, evaluation, projection (same settings as the Colab notebook)
- charts.py     every visualization
- styles.py     theme / CSS
- data/schools_raw.csv  bundled sample dataset (used when nothing is uploaded)
- .streamlit/config.toml  colour theme

Edit PROJECT_TITLE, AUTHOR and COURSE at the top of app.py before submitting.
