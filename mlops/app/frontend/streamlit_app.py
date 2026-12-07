
import streamlit as st
import pandas as pd
import requests
import json

from app.config.settings import (
    API_URL,
    EXCLUDED_COLUMNS
)


# ============================================
# 1. PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="MineGuard AI",
    page_icon="⛏️",
    layout="wide"
)


# ============================================
# 2. API FUNCTIONS
# ============================================

def api_health():

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:

        return None


def get_features():

    response = requests.get(
        f"{API_URL}/features",
        timeout=10
    )

    response.raise_for_status()

    return response.json()["features"]


def predict_records(df):

    payload = {
        "records": df.to_dict(
            orient="records"
        )
    }

    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()


# ============================================
# 3. SIDEBAR
# ============================================

st.sidebar.title("⛏️ MineGuard AI")

st.sidebar.caption(
    "Coal Mine Bearing Predictive Maintenance"
)

st.sidebar.divider()

health = api_health()

if health and health["model_loaded"]:

    st.sidebar.success("Backend Connected")

else:

    st.sidebar.error("Backend Disconnected")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Batch Prediction",
        "Single Prediction",
        "About"
    ]
)


# ============================================
# 4. BACKEND VALIDATION
# ============================================

if not health or not health["model_loaded"]:

    st.title("MineGuard AI")

    st.error(
        "FastAPI is unavailable or the ML model "
        "could not be loaded."
    )

    st.code(
        "uvicorn app.backend.main:app --reload"
    )

    st.stop()


try:

    FEATURES = get_features()

except requests.RequestException as error:

    st.error(f"Unable to retrieve model features: {error}")

    st.stop()


# ============================================
# 5. HEADER
# ============================================

st.title("⛏️ MineGuard AI")

st.caption(
    "Intelligent Coal Mine Bearing Failure Prediction"
)

st.divider()


# ============================================
# 6. DASHBOARD
# ============================================

if page == "Dashboard":

    st.subheader("System Dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Backend Status",
        "Online"
    )

    c2.metric(
        "ML Model",
        "Loaded"
    )

    c3.metric(
        "Total Features",
        len(FEATURES)
    )

    st.divider()

    st.subheader("Application Overview")

    st.write("""
    MineGuard AI predicts whether a coal mine bearing
    is likely to experience failure within the next
    seven days.

    The application uses a trained machine learning
    model and a saved preprocessing transformer.
    """)

    st.subheader("Prediction Workflow")

    st.markdown("""
    1. Upload coal mine sensor data.
    2. Validate input features.
    3. Send records to FastAPI.
    4. Preprocess data using transformer.pkl.
    5. Predict using best_model.pkl.
    6. Display bearing failure predictions.
    """)


# ============================================
# 7. BATCH PREDICTION
# ============================================

elif page == "Batch Prediction":

    st.subheader("Batch Failure Prediction")

    uploaded_file = st.file_uploader(
        "Upload Sensor Dataset",
        type=["csv"]
    )

    if uploaded_file:

        try:

            df = pd.read_csv(uploaded_file)

            st.success("Dataset uploaded!")

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            # Remove excluded columns
            X = df.drop(
                columns=EXCLUDED_COLUMNS,
                errors="ignore"
            )

            # Check missing model features
            missing = [
                col for col in FEATURES
                if col not in X.columns
            ]

            if missing:

                st.error(
                    f"Missing features: {missing}"
                )

            else:

                # Match original training feature order
                X = X[FEATURES].copy()

                c1, c2 = st.columns(2)

                c1.metric(
                    "Total Records",
                    len(X)
                )

                c2.metric(
                    "Model Features",
                    len(FEATURES)
                )

                if st.button(
                    "Generate Predictions",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Sending records to FastAPI..."
                    ):

                        result = predict_records(X)

                        predictions = pd.DataFrame(
                            result["results"]
                        )

                        output = df.reset_index(
                            drop=True
                        ).copy()

                        output["predicted_failure"] = (
                            predictions["prediction"]
                        )

                        output["prediction_label"] = (
                            predictions["prediction_label"]
                        )

                        output["failure_probability"] = (
                            predictions["failure_probability"]
                        )

                        output["risk_level"] = (
                            predictions["risk_level"]
                        )

                        st.session_state[
                            "prediction_output"
                        ] = output

                        st.success(
                            "Predictions generated successfully!"
                        )

            # Display results
            if "prediction_output" in st.session_state:

                output = st.session_state[
                    "prediction_output"
                ]

                st.divider()

                st.subheader("Prediction Analytics")

                total = len(output)

                failures = int(
                    (output["predicted_failure"] == 1).sum()
                )

                safe = total - failures

                failure_rate = (
                    failures / total * 100
                    if total > 0
                    else 0
                )

                high = int(
                    (output["risk_level"] == "High").sum()
                )

                medium = int(
                    (output["risk_level"] == "Medium").sum()
                )

                low = int(
                    (output["risk_level"] == "Low").sum()
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Total Records", total)

                c2.metric("Failures Predicted", failures)

                c3.metric("Safe Predicted", safe)

                c4.metric(
                    "Failure Rate",
                    f"{failure_rate:.2f}%"
                )

                st.subheader("Failure Distribution")

                chart1, chart2 = st.columns(2)

                with chart1:

                    st.write("Failure Prediction")

                    st.bar_chart(
                        pd.Series({
                            "Failure": failures,
                            "No Failure": safe
                        })
                    )

                with chart2:

                    st.write("Risk Classification")

                    st.bar_chart(
                        pd.Series({
                            "High": high,
                            "Medium": medium,
                            "Low": low
                        })
                    )

                st.subheader("Detailed Results")

                st.dataframe(
                    output,
                    use_container_width=True
                )

                csv = output.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Report",
                    data=csv,
                    file_name="MineGuard_Prediction_Report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except requests.RequestException as error:

            st.error(
                f"Backend request failed: {error}"
            )

        except Exception as error:

            st.error(
                f"Prediction error: {error}"
            )


# ============================================
# 8. SINGLE PREDICTION
# ============================================

elif page == "Single Prediction":

    st.subheader("Individual Bearing Prediction")

    st.write(
        "Provide one sensor record in JSON format."
    )

    template = {
        feature: None
        for feature in FEATURES
    }

    input_json = st.text_area(
        "Sensor Input",
        value=json.dumps(
            template,
            indent=4
        ),
        height=400
    )

    if st.button(
        "Predict Bearing Failure",
        type="primary",
        use_container_width=True
    ):

        try:

            record = json.loads(input_json)

            if not isinstance(record, dict):

                raise ValueError(
                    "Input must be a JSON object."
                )

            missing = [
                col for col in FEATURES
                if col not in record
            ]

            if missing:

                raise ValueError(
                    f"Missing features: {missing}"
                )

            if any(
                record[col] is None
                for col in FEATURES
            ):

                raise ValueError(
                    "Please provide all feature values."
                )

            X = pd.DataFrame(
                [record]
            )[FEATURES]

            result = predict_records(X)

            prediction = result["results"][0]

            st.divider()

            if prediction["prediction"] == 1:

                st.error(
                    "Bearing Failure Predicted Within 7 Days"
                )

            else:

                st.success(
                    "No Bearing Failure Predicted Within 7 Days"
                )

            c1, c2 = st.columns(2)

            probability = prediction[
                "failure_probability"
            ]

            c1.metric(
                "Failure Probability",
                (
                    f"{probability * 100:.2f}%"
                    if probability is not None
                    else "Unavailable"
                )
            )

            c2.metric(
                "Risk Level",
                prediction["risk_level"]
            )

            if probability is not None:

                st.progress(
                    max(0.0, min(1.0, probability))
                )

        except requests.RequestException as error:

            st.error(
                f"API error: {error}"
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ============================================
# 9. ABOUT
# ============================================

elif page == "About":

    st.subheader("About MineGuard AI")

    st.markdown("""
    ### Project Objective

    Predict potential coal mine bearing failures
    within seven days using machine learning.

    ### Technology Stack

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - FastAPI
    - Pydantic
    - REST API

    ### Saved ML Artifacts

    - best_model.pkl
    - transformer.pkl

    ### Target Variable

    `failure_within_7_days`

    ### Excluded Columns

    `record_id`, `timestamp`, `mine_id`,
    `conveyor_id`, `idler_id`,
    `failure_within_7_days`
    """)


# ============================================
# 10. FOOTER
# ============================================

st.divider()

st.caption(
    "MineGuard AI | Streamlit + FastAPI + Pydantic"
)
