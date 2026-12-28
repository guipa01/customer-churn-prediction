import pandas as pd
import streamlit as st

from src.config import MODEL_PATH, RESULTS_DIR
from src.predict import load_model, predict_customer, predict_batch


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------

@st.cache_resource
def get_model(model_version):
    """Load and cache the trained model artifact."""

    return load_model()


if not MODEL_PATH.exists():
    st.error("Trained model not found. Run python -m src.train first.")
    st.stop()


artifact = get_model(MODEL_PATH.stat().st_mtime_ns)

threshold = artifact["threshold"]
model_name = artifact["model_name"]


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def display_prediction(result):
    """Display an individual customer's prediction."""

    probability = result["churn_probability"]
    prediction = result["churn_prediction"]

    st.divider()

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )

    col2.metric(
        "Decision Threshold",
        f"{threshold:.2%}"
    )

    col3.metric(
        "Prediction",
        "Churn" if prediction else "No Churn"
    )

    st.progress(float(probability))

    if prediction:
        st.warning(
            "This customer has been identified as being at risk of churn."
        )

        st.markdown("#### Suggested retention actions")

        st.markdown(
            """
            - Contact the customer to assess satisfaction.
            - Review subscription and pricing options.
            - Investigate potential service issues.
            """
        )

    else:
        st.success(
            "This customer is below the selected churn threshold."
        )

        st.markdown("#### Suggested actions")

        st.markdown(
            """
            - Maintain regular customer engagement.
            - Continue monitoring customer satisfaction.
            """
        )

    st.caption(
        "Predictions are estimates based on historical customer data."
    )


def individual_prediction():
    """Render the individual customer prediction interface."""

    st.header("Individual Prediction")

    st.write(
        "Enter customer information to estimate the probability of churn."
    )

    # Customer information

    st.subheader("Customer Information")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"]
        )

    with col3:
        partner = st.selectbox(
            "Partner",
            ["No", "Yes"]
        )

    with col4:
        dependents = st.selectbox(
            "Dependents",
            ["No", "Yes"]
        )

    st.divider()

    # Subscription information

    st.subheader("Subscription Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        tenure = st.slider(
            "Tenure (months)",
            min_value=1,
            max_value=72,
            value=12
        )

    with col2:
        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

    with col3:
        internet_service = st.selectbox(
            "Internet Service",
            ["Fiber optic", "DSL", "No"]
        )

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

    with col2:
        if phone_service == "Yes":
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes"]
            )
        else:
            multiple_lines = "No phone service"
            st.info("No phone service selected.")

    st.divider()

    # Internet services

    st.subheader("Additional Services")

    if internet_service != "No":

        col1, col2, col3 = st.columns(3)

        with col1:
            online_security = st.selectbox(
                "Online Security",
                ["No", "Yes"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["No", "Yes"]
            )

        with col2:
            device_protection = st.selectbox(
                "Device Protection",
                ["No", "Yes"]
            )

            tech_support = st.selectbox(
                "Technical Support",
                ["No", "Yes"]
            )

        with col3:
            streaming_tv = st.selectbox(
                "Streaming TV",
                ["No", "Yes"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["No", "Yes"]
            )

    else:

        st.info("Additional internet services are unavailable.")

        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"

    st.divider()

    # Billing information

    st.subheader("Billing Information")

    col1, col2 = st.columns(2)

    with col1:
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=85.0,
            step=0.5
        )

    with col2:
        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=1020.0,
            step=10.0
        )

    # Construct customer input

    customer = {
        "gender": gender,
        "SeniorCitizen": int(senior_citizen == "Yes"),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    st.write("")

    if st.button(
        "Predict Churn",
        type="primary",
        use_container_width=True
    ):

        try:
            result = predict_customer(customer, artifact)
            display_prediction(result)

        except ValueError as error:
            st.error(str(error))


def batch_prediction():
    """Render the batch prediction interface."""

    st.header("Batch Prediction")

    st.write(
        "Upload a CSV file containing customer information "
        "to generate multiple churn predictions."
    )

    with st.expander("Required CSV columns"):

        required_features = artifact["features"]

        st.dataframe(
            pd.DataFrame({"Feature": required_features}),
            hide_index=True,
            use_container_width=True
        )

        template = pd.DataFrame(columns=required_features)

        st.download_button(
            label="Download CSV template",
            data=template.to_csv(index=False),
            file_name="customer_template.csv",
            mime="text/csv"
        )

    uploaded_file = st.file_uploader(
        "Upload customer data",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(
                uploaded_file,
                dtype={"customerID": str}
            )

            st.subheader("Dataset Preview")

            st.dataframe(
                data.head(10),
                use_container_width=True
            )

            st.caption(f"{len(data):,} customers loaded")

            predictions = predict_batch(data, artifact)

            total = len(predictions)
            churners = int(predictions["ChurnPrediction"].sum())
            non_churners = total - churners
            churn_rate = churners / total

            st.divider()

            st.subheader("Prediction Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Customers", f"{total:,}")
            col2.metric("Predicted Churners", f"{churners:,}")
            col3.metric("Predicted Non-Churners", f"{non_churners:,}")
            col4.metric("Predicted Churn Rate", f"{churn_rate:.2%}")

            st.subheader("Predicted Churn Distribution")

            distribution = pd.DataFrame(
                {
                    "Customers": [non_churners, churners]
                },
                index=["No Churn", "Churn"]
            )

            st.bar_chart(distribution)

            st.subheader("Customer Predictions")

            ranked_predictions = predictions.sort_values(
                "ChurnProbability",
                ascending=False
            )

            st.dataframe(
                ranked_predictions,
                use_container_width=True
            )

            st.download_button(
                label="Download Predictions",
                data=predictions.to_csv(index=False),
                file_name="churn_predictions.csv",
                mime="text/csv",
                type="primary"
            )

        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Unable to process the dataset. {error}")


def model_overview():
    """Render model information and evaluation results."""

    st.header("Model Overview")

    st.write(
        "This application uses a tuned Random Forest classifier "
        "to estimate customer churn risk."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", model_name)
    col2.metric("Input Features", len(artifact["features"]))
    col3.metric("Decision Threshold", f"{threshold:.2%}")

    st.divider()

    st.subheader("Model Performance")

    metrics_path = RESULTS_DIR / "test_metrics.csv"

    if metrics_path.exists():

        metrics = pd.read_csv(
            metrics_path,
            index_col=0
        )["Value"]

        col1, col2, col3 = st.columns(3)

        col1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
        col2.metric("Precision", f"{metrics['Precision']:.2%}")
        col3.metric("Recall", f"{metrics['Recall']:.2%}")

        col1, col2, col3 = st.columns(3)

        col1.metric("F1-score", f"{metrics['F1']:.4f}")
        col2.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
        col3.metric(
            "Average Precision",
            f"{metrics['Average Precision']:.4f}"
        )

        st.caption("Performance measured on the held-out test dataset.")

    else:
        st.info("Evaluation metrics have not been generated yet.")

    st.divider()

    st.subheader("Development Methodology")

    st.markdown(
        """
        1. Exploratory data analysis
        2. Data cleaning and preprocessing
        3. Stratified train-test splitting
        4. Baseline model evaluation
        5. Five-fold cross-validation
        6. Random Forest and XGBoost hyperparameter tuning
        7. Classification threshold optimization
        8. Final evaluation on unseen data
        """
    )

    st.subheader("Model Selection")

    st.write(
        "Random Forest was selected because it achieved the "
        "highest out-of-fold recall while satisfying a minimum "
        "precision constraint of 60%."
    )

    st.subheader("Optimized Hyperparameters")

    st.json(artifact["hyperparameters"])

    st.subheader("Limitations")

    st.markdown(
        """
        - Trained on a single telecommunications dataset.
        - Performance may differ across customer populations.
        - Predicted probabilities may require calibration.
        - Predictions should support human decision-making.
        - The model does not establish causal relationships.
        """
    )


# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------

with st.sidebar:

    st.title("Churn Predictor")

    st.caption("Customer Retention Analytics")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Individual Prediction",
            "Batch Prediction",
            "Model Overview"
        ]
    )

    st.divider()

    st.markdown("**Active Model**")
    st.write(model_name)

    st.markdown("**Decision Threshold**")
    st.write(f"{threshold:.2%}")

    st.divider()

    st.caption("Machine Learning Portfolio Project")


# ---------------------------------------------------------
# Application routing
# ---------------------------------------------------------

if page == "Individual Prediction":
    individual_prediction()

elif page == "Batch Prediction":
    batch_prediction()

elif page == "Model Overview":
    model_overview()