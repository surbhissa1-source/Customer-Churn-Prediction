
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# ---------------- FILE PATHS ----------------
BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "improved_churn_model.pkl")
feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")

DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )
    data = data.dropna(subset=["TotalCharges"])
    return data

df = load_data()

# ---------------- CUSTOM CSS ----------------

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F7F9FC;
}

/* Main heading */
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #173B70;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    color: #64748b;
    font-size: 16px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #102A43;
}

section[data-testid="stSidebar"] * {
    color: white;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #173B70;
    font-weight: 750;
}

/* Section headings */
h1, h2, h3 {
    color: #173B70;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

/* Chart containers */
div[data-testid="stPlotlyChart"] {
    background-color: white;
    padding: 10px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------
st.sidebar.title("📊 Churn Analytics")
st.sidebar.write("Telecom Customer Dashboard")

page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Churn Prediction", "Customer Insights"]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Project | Python + Streamlit")

# =====================================================
# PAGE 1: OVERVIEW
# =====================================================
if page == "Overview":

    st.markdown(
        '<p class="main-title">Customer Churn Dashboard</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<p class="subtitle">Understand customer behaviour and churn patterns.</p>',
        unsafe_allow_html=True
    )

    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    stayed = (df["Churn"] == "No").sum()
    churn_rate = churned / total_customers * 100
    avg_monthly = df["MonthlyCharges"].mean()
    avg_tenure = df["tenure"].mean()

    # KPI CARDS
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned:,}")
    c3.metric("Churn Rate", f"{churn_rate:.2f}%")
    c4.metric("Avg. Monthly Charges", f"${avg_monthly:.2f}")

    # Revenue at Risk
    revenue_at_risk = df.loc[
        df["Churn"] == "Yes", "MonthlyCharges"
    ].sum()

    st.divider()
    st.subheader("💰 Business Revenue Insights")

    r1, r2 = st.columns(2)

    r1.metric(
        "Monthly Revenue at Risk",
        f"${revenue_at_risk:,.2f}"
    )

    r2.metric(
        "Average Customer Tenure",
        f"{avg_tenure:.1f} months"
    )

    st.caption(
        "Revenue at Risk represents the combined monthly charges "
        "of customers who have churned in the dataset. "
        "It is an estimate, not guaranteed future revenue loss."
    )

    st.divider()

    # CHARTS
    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")

        churn_data = df["Churn"].value_counts().reset_index()
        churn_data.columns = ["Churn Status", "Customers"]

        fig = px.pie(
            churn_data,
            names="Churn Status",
            values="Customers",
            hole=0.55,
            title="Churn vs Stayed Customers"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Churn by Contract Type")

        contract_data = (
            df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig2 = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Customer Churn by Contract"
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    left2, right2 = st.columns(2)

    with left2:
        st.subheader("Churn by Internet Service")

        internet_data = (
            df.groupby(["InternetService", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig3 = px.bar(
            internet_data,
            x="InternetService",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Internet Service vs Churn"
        )
        st.plotly_chart(fig3, use_container_width=True)

    with right2:
        st.subheader("Monthly Charges Distribution")

        fig4 = px.box(
            df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges: Churn vs Stayed"
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.info(
        f"Average customer tenure is {avg_tenure:.1f} months. "
        "Use the Customer Insights page to explore churn patterns."
    )

# =====================================================
# PAGE 2: CHURN PREDICTION
# =====================================================
elif page == "Churn Prediction":

    st.title("🔮 Customer Churn Prediction")
    st.write("Enter customer information to predict churn.")

    with st.form("customer_form"):

        st.subheader("Personal Information")
        a, b, c, d = st.columns(4)

        with a:
            gender = st.selectbox("Gender", ["Female", "Male"])
        with b:
            senior = st.selectbox("Senior Citizen", [0, 1])
        with c:
            partner = st.selectbox("Partner", ["Yes", "No"])
        with d:
            dependents = st.selectbox("Dependents", ["Yes", "No"])

        st.subheader("Services and Tenure")
        a, b, c = st.columns(3)

        with a:
            tenure = st.slider("Tenure (Months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )

        with b:
            internet = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            security = st.selectbox(
                "Online Security", ["Yes", "No", "No internet service"]
            )
            backup = st.selectbox(
                "Online Backup", ["Yes", "No", "No internet service"]
            )

        with c:
            protection = st.selectbox(
                "Device Protection", ["Yes", "No", "No internet service"]
            )
            support = st.selectbox(
                "Tech Support", ["Yes", "No", "No internet service"]
            )
            tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
            )

        st.subheader("Billing Information")
        a, b = st.columns(2)

        with a:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        with b:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )
            monthly = st.number_input(
                "Monthly Charges", min_value=0.0, value=70.0
            )
            total = st.number_input(
                "Total Charges", min_value=0.0, value=840.0
            )

        submitted = st.form_submit_button(
            "Predict Churn", use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        customer_encoded = pd.get_dummies(
            customer, drop_first=True, dtype=int
        )

        customer_encoded = customer_encoded.reindex(
            columns=feature_columns, fill_value=0
        )

        prediction = model.predict(customer_encoded)[0]
        probability = model.predict_proba(customer_encoded)[0][1]

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.error("⚠️ Customer is likely to CHURN!")
            else:
                st.success("✅ Customer is likely to STAY!")

        with col2:
            st.metric("Predicted Churn Probability", f"{probability:.2%}")

        st.progress(float(probability))

        if probability >= 0.5:
            st.warning(
                "This customer is classified as likely to churn. "
                "Consider reviewing their service experience."
            )
        else:
            st.info(
                "This customer is classified as likely to stay. "
                "Continue monitoring customer satisfaction."
            )

# =====================================================
# PAGE 3: CUSTOMER INSIGHTS
# =====================================================
elif page == "Customer Insights":

    st.title("📈 Customer Insights")
    st.write("Explore customer behaviour and identify churn patterns.")

    # Churn rate by contract
    contract_insights = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    # Churn by Payment Method
    st.subheader("Churn Rate by Payment Method")

    payment_insights = (
        df.groupby("PaymentMethod")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
        .sort_values("Churn Rate", ascending=False)
    )

    fig_payment = px.bar(
        payment_insights,
        x="PaymentMethod",
        y="Churn Rate",
        text_auto=".1f",
        title="Which Payment Method Has Higher Churn?"
    )

    st.plotly_chart(fig_payment, width="stretch")


    st.subheader("Churn Rate by Contract")

    fig = px.bar(
        contract_insights,
        x="Contract",
        y="Churn Rate",
        text_auto=".1f",
        title="Percentage of Customers Leaving by Contract"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Churn rate by tenure group
    df_insights = df.copy()

    df_insights["Tenure Group"] = pd.cut(
        df_insights["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months"]
    )

    tenure_insights = (
        df_insights.groupby("Tenure Group", observed=False)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    st.subheader("Churn Rate by Customer Tenure")

    fig2 = px.bar(
        tenure_insights,
        x="Tenure Group",
        y="Churn Rate",
        text_auto=".1f",
        title="How Customer Tenure Relates to Churn"
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Monthly charges insights
    
        # Churn Heatmap: Contract vs Tenure
    st.subheader("Customer Churn Risk: Contract vs Tenure")

    heatmap_data = df_insights.copy()
    heatmap_data["ChurnFlag"] = (
        heatmap_data["Churn"] == "Yes"
    ).astype(int)

    heatmap_table = heatmap_data.pivot_table(
        index="Tenure Group",
        columns="Contract",
        values="ChurnFlag",
        aggfunc="mean"
    ) * 100

    fig_heatmap = px.imshow(
        heatmap_table,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Blues",
        labels={
            "x": "Contract Type",
            "y": "Customer Tenure",
            "color": "Churn Rate (%)"
        },
        title="Churn Rate Across Contract and Tenure Groups"
    )

    st.plotly_chart(fig_heatmap, width="stretch")

    st.subheader("Monthly Charges by Churn Status")

    fig3 = px.histogram(
        df,
        x="MonthlyCharges",
        color="Churn",
        barmode="overlay",
        opacity=0.65,
        title="Monthly Charges Distribution"
    )

    st.plotly_chart(fig3, width="stretch")

    st.subheader("Business Findings")

    st.markdown("""
    - Month-to-month contract customers show a higher churn tendency.
    - Customers with shorter tenure are an important group to monitor.
    - Monthly charges can be explored as a factor associated with churn.
    - Businesses can use these insights to design customer retention strategies.
    """)
st.divider()
st.caption("Customer Churn Analytics & Prediction | Built with Python, Scikit-learn and Streamlit")
