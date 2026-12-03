import pandas as pd
import streamlit as st
import requests
from datetime import datetime

# ---------------------------------
# 1. Page configuration
# ---------------------------------

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000/predict"

# ---------------------------------
# 2. Custom styling
# ---------------------------------


st.markdown("""
<style>
@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1220;
    color: #F8FAFC;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    font-weight: 700 !important;
}

.stTextInput input {
    background: #111C2E !important;
    color: #F8FAFC !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    padding: 14px !important;
}

.stButton button,
.stFormSubmitButton button {
    background: #0891B2 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    min-height: 45px;
    transition: 0.2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #06B6D4 !important;
    border: none !important;
}

[data-testid="stMetric"] {
    background: #111C2E;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #22D3EE;
}

[data-testid="stExpander"] {
    background: #111C2E;
    border: 1px solid #263449;
    border-radius: 12px;
}

.stProgress > div > div > div {
    background-color: #22D3EE;
}

hr {
    border-color: #263449;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# 3. Session state
# ---------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------
# 4. Header
# ---------------------------------

st.title("🛡️ PhishGuard AI")
st.subheader("Intelligent Phishing URL Detection System")

st.write(
    "Analyze suspicious URLs using machine learning "
    "and identify potential phishing threats."
)

st.divider()

# ---------------------------------
# 5. URL input
# ---------------------------------

st.markdown("### 🔍 URL Scanner")

with st.form("url_scanner"):

    url = st.text_input(
        "Enter website URL",
        placeholder="https://example.com/login"
    )

    scan_button = st.form_submit_button(
        "🚀 Scan URL",
        use_container_width=True
    )

# ---------------------------------
# 6. Send request to FastAPI
# ---------------------------------

if scan_button:

    if not url.strip():

        st.warning("Please enter a URL.")

    else:

        try:

            with st.spinner("Analyzing URL..."):

                response = requests.post(
                    API_URL,
                    json={"url": url.strip()},
                    timeout=15
                )

                response.raise_for_status()

                result = response.json()

            # Store history
            result["timestamp"] = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            st.session_state.history.insert(0, result)

            # ---------------------------------
            # 7. Display prediction
            # ---------------------------------

            st.divider()
            st.markdown("### Analysis Result")

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Submitted URL**")
                st.code(result["url"])

            with col2:
                st.write("**Classification**")

                if result["is_phishing"] == 1:

                    st.error("🚨 PHISHING DETECTED")

                else:

                    st.success("✅ CLASSIFIED AS LEGITIMATE")

            probability = result["phishing_probability"]

            st.metric(
                "Estimated phishing probability",
                f"{probability * 100:.2f}%"
            )

            st.progress(probability)

            if result["is_phishing"] == 1:

                st.warning(
                    "This URL was classified as phishing. "
                    "Avoid entering credentials or sensitive information."
                )

            else:

                st.info(
                    "The model classified this URL as legitimate. "
                    "This does not guarantee that the website is safe."
                )

            st.caption(
                f"Prediction model: {result['model']}"
            )
            



        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. "
                "Make sure your backend is running on port 8000."
            )

        except requests.exceptions.Timeout:

            st.error("API request timed out. Please try again.")

        except requests.exceptions.HTTPError as e:

            st.error(f"API returned an error: {e}")

        except requests.exceptions.RequestException as e:

            st.error(f"Request failed: {e}")

        except (KeyError, ValueError):

            st.error("Received an invalid response from the API.")

# ---------------------------------
# SHAP Explainability
# ---------------------------------

st.divider()
st.markdown("### 🧠 Why did the model predict this?")

try:

    explain_response = requests.post(
        "http://127.0.0.1:8000/explain",
        json={"url": result["url"]},
        timeout=30
    )

    explain_response.raise_for_status()

    explanation = explain_response.json()

    explanation_df = pd.DataFrame(
        explanation["top_features"]
    )

    st.write("Top influencing URL features")

    st.dataframe(
        explanation_df[
            ["feature", "feature_value", "shap_value"]
        ],
        use_container_width=True
    )

    chart_df = explanation_df.set_index("feature")[
        ["shap_value"]
    ]

    st.bar_chart(chart_df)

    st.caption(
        "Positive SHAP values push the model output "
        "toward phishing; negative values push it "
        "toward legitimate. Values are in raw model-output space."
    )

except requests.exceptions.RequestException as e:

    st.warning(f"Could not retrieve SHAP explanation: {e}")

# ---------------------------------
# 8. Scan history
# ---------------------------------

st.divider()

st.markdown("### 📋 Recent Scan History")

if st.session_state.history:

    for item in st.session_state.history:

        label = item["prediction"]

        with st.expander(
            f"{label} | {item['url']}"
        ):

            st.write("URL:", item["url"])

            st.write("Prediction:", label)

            st.write(
                "Phishing probability:",
                f"{item['phishing_probability'] * 100:.2f}%"
            )

            st.caption(item["timestamp"])

    if st.button("Clear Scan History"):

        st.session_state.history = []
        st.rerun()

else:

    st.info("No URLs scanned yet.")

# ---------------------------------
# 9. Footer
# ---------------------------------

st.divider()

st.caption(
    "PhishGuard AI | Powered by Python, FastAPI and XGBoost"
)

st.caption(
    "Machine-learning predictions are not a guarantee "
    "of website safety. Always verify suspicious websites."
)
