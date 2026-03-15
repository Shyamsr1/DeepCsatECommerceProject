from __future__ import annotations

# =========================================================
# DeepCSAT Streamlit App
# This aligns with :
# - latest train.py
# - latest predict.py
# - feature_info.json class mapping
# =========================================================

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from data import add_time_features, clean_dataframe_columns


# =========================================================
# Constants
# =========================================================
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "best_model.keras"
META_PATH = ARTIFACTS_DIR / "feature_info.json"
APP_LOG_PATH = Path("outputs/app_predictions_log.csv")


# =========================================================
# Dynamic category -> sub-category mapping
# =========================================================
CATEGORY_SUBCATEGORY_MAP = {
    "Delivery": [
        "Late Delivery",
        "Order Delivered",
        "Delivery Rescheduled",
        "Delivery Update Provided",
        "Package Delayed",
        "Delivery Attempt Failed",
        "On-time Delivery",
    ],
    "Product Issue": [
        "Damaged Product",
        "Wrong Item",
        "Defective Product",
        "Missing Parts",
        "Replacement Requested",
        "Replacement Approved",
        "Issue Resolved",
    ],
    "Payment": [
        "Payment Failure",
        "Double Charge",
        "Refund Delay",
        "Payment Verification",
        "Refund Processed",
        "Refund Successful",
    ],
    "Return": [
        "Return Request",
        "Return Pickup Delay",
        "Return Approved",
        "Return Completed",
        "Easy Return",
        "Return Status Update",
    ],
    "Refund": [
        "Refund Delay",
        "Refund Initiated",
        "Refund Processed",
        "Refund Successful",
        "Partial Refund",
        "Refund Confirmation",
    ],
    "Service": [
        "Quick Resolution",
        "Issue Clarified",
        "Agent Guided Properly",
        "Problem Solved",
        "Excellent Support",
        "Follow-up Provided",
        "Callback Completed",
    ],
    "Order": [
        "Order Confirmation",
        "Order Modification",
        "Order Cancellation",
        "Order Tracking",
        "Order Delivered",
        "Order Updated",
    ],
    "Installation": [
        "Installation Support",
        "Setup Guidance",
        "Demo Completed",
        "Technician Assigned",
        "Installation Completed",
    ],
    "Account": [
        "Login Issue",
        "Password Reset",
        "Profile Update",
        "Account Verified",
        "Access Restored",
    ],
}


# =========================================================
# Cache model and metadata
# =========================================================
@st.cache_resource
def load_model_and_meta():
    """
    Load the production model and feature metadata.

    compile=False is safer for inference-only loading.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not META_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {META_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


# =========================================================
# Helper: label with example
# =========================================================
def _label_with_example(col_name: str, example: str) -> str:
    return f"{col_name} (Example: {example})"


# =========================================================
# Tensor helpers
# =========================================================
def make_string_tensor(value):
    """
    Convert one string value into TensorFlow string tensor shape (1,1).
    """
    value = "" if value is None else str(value)
    return tf.convert_to_tensor([[value]], dtype=tf.string)


def make_float32_tensor(value):
    """
    Convert one numeric value into TensorFlow float32 tensor shape (1,1).
    Invalid or blank values become 0.0.
    """
    try:
        if value is None or str(value).strip() == "":
            value = 0.0
        value = float(value)
    except Exception:
        value = 0.0
    return tf.convert_to_tensor([[value]], dtype=tf.float32)


# =========================================================
# Session state defaults
# =========================================================
def init_session_state():
    defaults = {
        "customer_remarks": "",
        "channel_name": "",
        "category": "",
        "sub_category": "",
        "customer_city": "",
        "product_category": "",
        "agent_name": "",
        "supervisor": "",
        "manager": "",
        "tenure_bucket": "",
        "agent_shift": "",
        "order_date_time": "",
        "issue_reported_at": "",
        "issue_responded": "",
        "survey_response_date": "",
        "item_price": 0.0,
        "connected_handling_time": 0.0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# =========================================================
# Clear all inputs
# =========================================================
def clear_all_inputs():
    st.session_state["customer_remarks"] = ""
    st.session_state["channel_name"] = ""
    st.session_state["category"] = ""
    st.session_state["sub_category"] = ""
    st.session_state["customer_city"] = ""
    st.session_state["product_category"] = ""
    st.session_state["agent_name"] = ""
    st.session_state["supervisor"] = ""
    st.session_state["manager"] = ""
    st.session_state["tenure_bucket"] = ""
    st.session_state["agent_shift"] = ""
    st.session_state["order_date_time"] = ""
    st.session_state["issue_reported_at"] = ""
    st.session_state["issue_responded"] = ""
    st.session_state["survey_response_date"] = ""
    st.session_state["item_price"] = 0.0
    st.session_state["connected_handling_time"] = 0.0


# =========================================================
# Validation
# =========================================================
def validate_inputs() -> tuple[bool, str]:
    """
    Validate required fields before prediction.
    """
    required_text_fields = [
        ("Customer Remarks", st.session_state["customer_remarks"]),
        ("channel_name", st.session_state["channel_name"]),
        ("category", st.session_state["category"]),
        ("Sub-category", st.session_state["sub_category"]),
        ("Customer_City", st.session_state["customer_city"]),
        ("Product_category", st.session_state["product_category"]),
        ("Agent_name", st.session_state["agent_name"]),
        ("Supervisor", st.session_state["supervisor"]),
        ("Manager", st.session_state["manager"]),
        ("Tenure Bucket", st.session_state["tenure_bucket"]),
        ("Agent Shift", st.session_state["agent_shift"]),
    ]

    for field_name, field_value in required_text_fields:
        if field_value is None or str(field_value).strip() == "":
            return False, f"Enter proper values. Missing: {field_name}"

    if float(st.session_state["item_price"]) <= 0:
        return False, "Enter proper values. Item_price must be greater than 0."

    if float(st.session_state["connected_handling_time"]) <= 0:
        return False, "Enter proper values. connected_handling_time must be greater than 0."

    return True, ""


# =========================================================
# Safe probability cleanup
# =========================================================
def get_safe_probabilities(outputs) -> np.ndarray:
    """
    Convert model output to a safe probability vector.
    Handles NaN/Inf/invalid sums gracefully.
    """
    if isinstance(outputs, tf.Tensor):
        probs = np.array(outputs.numpy()[0], dtype=np.float64)
    else:
        probs = np.array(outputs[0], dtype=np.float64)

    if np.isnan(probs).any() or np.isinf(probs).any():
        probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)

    if probs.sum() == 0:
        return np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)

    if (probs < 0).any() or (probs > 1).any() or not np.isclose(probs.sum(), 1.0, atol=1e-3):
        exp_vals = np.exp(probs - np.max(probs))
        probs = exp_vals / exp_vals.sum()

    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)

    if probs.sum() == 0:
        probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
    else:
        probs = probs / probs.sum()

    return probs


# =========================================================
# Build single-record dataframe from UI
# =========================================================
def build_input_record(text_col: str) -> Dict:
    """
    Create one inference record from UI inputs.
    """
    return {
        text_col: st.session_state["customer_remarks"],
        "channel_name": st.session_state["channel_name"],
        "category": st.session_state["category"],
        "Sub-category": st.session_state["sub_category"],
        "Customer_City": st.session_state["customer_city"],
        "Product_category": st.session_state["product_category"],
        "Agent_name": st.session_state["agent_name"],
        "Supervisor": st.session_state["supervisor"],
        "Manager": st.session_state["manager"],
        "Tenure Bucket": st.session_state["tenure_bucket"],
        "Agent Shift": st.session_state["agent_shift"],
        "order_date_time": st.session_state["order_date_time"],
        "Issue_reported at": st.session_state["issue_reported_at"],
        "issue_responded": st.session_state["issue_responded"],
        "Survey_response_Date": st.session_state["survey_response_date"],
        "Item_price": st.session_state["item_price"],
        "connected_handling_time": st.session_state["connected_handling_time"],
    }


# =========================================================
# Ensure expected columns exist
# =========================================================
def ensure_expected_columns(
    df: pd.DataFrame,
    text_col: str,
    cat_cols: List[str],
    num_cols: List[str],
) -> pd.DataFrame:
    """
    Make sure all expected feature columns exist before prediction.
    """
    out = df.copy()

    if text_col not in out.columns:
        out[text_col] = ""

    for c in cat_cols:
        if c not in out.columns:
            out[c] = ""

    for c in num_cols:
        if c not in out.columns:
            out[c] = 0.0

    return out


# =========================================================
# Convert one-row dataframe to model input tensors
# =========================================================
def build_model_input_tensors(
    df: pd.DataFrame,
    text_col: str,
    cat_cols: List[str],
    num_cols: List[str],
) -> Dict[str, tf.Tensor]:
    """
    Convert one processed dataframe row into the exact model input format.
    """
    x = {}

    x[text_col] = make_string_tensor(df.loc[0, text_col])

    for c in cat_cols:
        x[c] = make_string_tensor(df.loc[0, c])

    for c in num_cols:
        x[c] = make_float32_tensor(df.loc[0, c])

    return x


# =========================================================
# Optional logging for report integration
# =========================================================
def append_prediction_log(record_df: pd.DataFrame, pred: int, probs: np.ndarray) -> None:
    """
    Save app predictions to outputs/app_predictions_log.csv.

    This does not directly update reports.py automatically,
    but it makes app-level predictions available for reporting later.
    """
    APP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    out = record_df.copy()
    out["predicted_csat"] = pred
    out["p1"] = float(probs[0])
    out["p2"] = float(probs[1])
    out["p3"] = float(probs[2])
    out["p4"] = float(probs[3])
    out["p5"] = float(probs[4])

    if APP_LOG_PATH.exists():
        old = pd.read_csv(APP_LOG_PATH, encoding="utf-8", encoding_errors="ignore")
        out = pd.concat([old, out], ignore_index=True)

    out.to_csv(APP_LOG_PATH, index=False)


# =========================================================
# Main app
# =========================================================
def main():
    st.set_page_config(page_title="DeepCSAT - CSAT Predictor", layout="wide")
    init_session_state()

    model, meta = load_model_and_meta()

    text_col = meta["text_col"]
    cat_cols = meta["categorical_cols"]
    num_cols = meta["numeric_cols"]
    classes = meta.get("classes", [1, 2, 3, 4, 5])

    st.title("DeepCSAT – E-Commerce CSAT Score Prediction (ANN)")
    st.write("Enter a new customer support interaction and predict the CSAT score.")
    st.caption("Production model loaded: artifacts/best_model.keras")

    # -----------------------------------------------------
    # Sidebar
    # -----------------------------------------------------
    st.sidebar.header("Input a New Support Interaction")

    channel_options = ["", "Chat", "Email", "Call", "Social Media", "WhatsApp", "Web Portal"]
    category_options = [""] + list(CATEGORY_SUBCATEGORY_MAP.keys())
    city_options = ["", "Chennai", "Bangalore", "Mumbai", "Delhi", "Hyderabad", "Pune", "Kolkata", "Coimbatore", "Noida"]
    product_options = ["", "Electronics", "Fashion", "Groceries", "Home", "Beauty", "Appliances", "Books", "Furniture"]
    tenure_options = ["", "0", "1", "2", "3", "4", "5"]
    shift_options = ["", "6 to 3", "9 to 6", "10 to 7", "11 to 11", "Night Shift"]

    # Customer feedback
    st.sidebar.subheader("Customer Feedback Input")
    st.sidebar.text_area(
        _label_with_example("Customer Remarks", "The agent was very helpful and resolved the issue quickly."),
        key="customer_remarks",
        help="Enter the customer complaint, feedback, or support remark.",
        height=120,
    )

    # Categorical inputs
    st.sidebar.subheader("Categorical Inputs")

    st.sidebar.selectbox(
        _label_with_example("channel_name", "Chat"),
        channel_options,
        key="channel_name",
    )

    selected_category = st.sidebar.selectbox(
        _label_with_example("category", "Service"),
        category_options,
        key="category",
    )

    sub_category_options = [""] + CATEGORY_SUBCATEGORY_MAP.get(selected_category, [])

    if st.session_state["sub_category"] not in sub_category_options:
        st.session_state["sub_category"] = ""

    st.sidebar.selectbox(
        _label_with_example("Sub-category", "Quick Resolution"),
        sub_category_options,
        key="sub_category",
    )

    st.sidebar.selectbox(
        _label_with_example("Customer_City", "Chennai"),
        city_options,
        key="customer_city",
    )

    st.sidebar.selectbox(
        _label_with_example("Product_category", "Electronics"),
        product_options,
        key="product_category",
    )

    # Free-text fields retained, but these can create unseen categories
    st.sidebar.text_input(
        _label_with_example("Agent_name", "Sam"),
        key="agent_name",
        help="Use values similar to training data where possible.",
    )

    st.sidebar.text_input(
        _label_with_example("Supervisor", "Sarah"),
        key="supervisor",
        help="Use values similar to training data where possible.",
    )

    st.sidebar.text_input(
        _label_with_example("Manager", "Shyam SR"),
        key="manager",
        help="Use values similar to training data where possible.",
    )

    st.sidebar.selectbox(
        _label_with_example("Tenure Bucket", "4"),
        tenure_options,
        key="tenure_bucket",
    )

    st.sidebar.selectbox(
        _label_with_example("Agent Shift", "9 to 6"),
        shift_options,
        key="agent_shift",
    )

    # Optional timestamps
    st.sidebar.subheader("Optional Timestamps")

    st.sidebar.text_input(
        "order_date_time (Example: 2026-02-04 10:00:00)",
        key="order_date_time",
        help="Format: YYYY-MM-DD HH:MM:SS",
    )

    st.sidebar.text_input(
        "Issue_reported at (Example: 2026-02-04 10:05:00)",
        key="issue_reported_at",
        help="Format: YYYY-MM-DD HH:MM:SS",
    )

    st.sidebar.text_input(
        "issue_responded (Example: 2026-02-04 10:06:00)",
        key="issue_responded",
        help="Format: YYYY-MM-DD HH:MM:SS",
    )

    st.sidebar.text_input(
        "Survey_response_Date (Example: 2026-02-04 10:10:00)",
        key="survey_response_date",
        help="Format: YYYY-MM-DD HH:MM:SS",
    )

    # Numeric inputs
    st.sidebar.subheader("Numeric Inputs")

    st.sidebar.number_input(
        "Item_price (Example: 1500.0)",
        min_value=0.0,
        step=1.0,
        key="item_price",
        help="Enter the item price as a number.",
    )

    st.sidebar.number_input(
        "connected_handling_time (Example: 2.0)",
        min_value=0.0,
        step=0.5,
        key="connected_handling_time",
        help="Enter the connected handling time as a number.",
    )

    st.sidebar.button("Clear Inputs", on_click=clear_all_inputs, use_container_width=True)

    # -----------------------------------------------------
    # Example guidance
    # -----------------------------------------------------
    with st.expander("Sample Good Inputs for CSAT 3 / 4 / 5"):
        st.markdown(
            """
**CSAT 3 (Neutral) – sample values**
- Customer Remarks: *The support was okay and the issue was explained properly.*
- channel_name: Chat
- category: Order
- Sub-category: Order Tracking
- Customer_City: Chennai
- Product_category: Home
- Agent_name: Sam
- Supervisor: Sarah
- Manager: Shyam SR
- Tenure Bucket: 2
- Agent Shift: 10 to 7
- order_date_time: 2026-02-04 10:00:00
- Issue_reported at: 2026-02-04 10:10:00
- issue_responded: 2026-02-04 10:25:00
- Survey_response_Date: 2026-02-04 12:00:00
- Item_price: 1200
- connected_handling_time: 10.0

**CSAT 4 (Satisfied) – sample values**
- Customer Remarks: *The agent was helpful and resolved my issue well.*
- channel_name: Email
- category: Refund
- Sub-category: Refund Processed
- Customer_City: Bangalore
- Product_category: Electronics
- Agent_name: Sam
- Supervisor: Sarah
- Manager: Shyam SR
- Tenure Bucket: 3
- Agent Shift: 9 to 6
- order_date_time: 2026-02-04 09:00:00
- Issue_reported at: 2026-02-04 09:15:00
- issue_responded: 2026-02-04 09:20:00
- Survey_response_Date: 2026-02-04 09:40:00
- Item_price: 1800
- connected_handling_time: 5.0

**CSAT 5 (Very Satisfied) – sample values**
- Customer Remarks: *Excellent support. The agent resolved my issue immediately and was very polite.*
- channel_name: Chat
- category: Service
- Sub-category: Quick Resolution
- Customer_City: Bangalore
- Product_category: Electronics
- Agent_name: Sam
- Supervisor: Sarah
- Manager: Shyam SR
- Tenure Bucket: 4
- Agent Shift: 9 to 6
- order_date_time: 2026-02-04 10:00:00
- Issue_reported at: 2026-02-04 10:05:00
- issue_responded: 2026-02-04 10:06:00
- Survey_response_Date: 2026-02-04 10:10:00
- Item_price: 1500
- connected_handling_time: 2.0
            """
        )

    # -----------------------------------------------------
    # Predict button
    # -----------------------------------------------------
    if st.button("Predict CSAT"):
        is_valid, validation_message = validate_inputs()

        if not is_valid:
            st.error(validation_message)
            return

        try:
            # 1. Build one-row input dataframe from UI
            record = build_input_record(text_col)
            df = pd.DataFrame([record])

            # 2. Clean text and categorical values exactly like training/predict.py
            df = clean_dataframe_columns(
                df,
                text_col=text_col,
                categorical_cols=tuple(cat_cols),
            )

            # 3. Apply datetime feature engineering exactly like training/predict.py
            df = add_time_features(
                df,
                ("order_date_time", "Issue_reported at", "issue_responded", "Survey_response_Date"),
            )

            # 4. Ensure all expected columns exist
            df = ensure_expected_columns(df, text_col, cat_cols, num_cols)

            # 5. Build model tensors
            x = build_model_input_tensors(df, text_col, cat_cols, num_cols)

            # 6. Predict
            outputs = model(x, training=False)
            probs = get_safe_probabilities(outputs)

            # 7. Decode using saved class mapping
            pred_idx = int(np.argmax(probs))
            pred = int(classes[pred_idx])

            csat_labels = {
                1: "Very Dissatisfied",
                2: "Dissatisfied",
                3: "Neutral",
                4: "Satisfied",
                5: "Very Satisfied",
            }

            result_text = f"Predicted CSAT Score: {pred} - {csat_labels.get(pred, 'Unknown')}"

            if pred in [1, 2]:
                st.error(result_text)
            elif pred == 3:
                st.warning(result_text)
            else:
                st.success(result_text)

            # 8. Probability display
            prob_dict = {
                str(classes[i]): round(float(probs[i]), 4)
                for i in range(len(classes))
            }

            st.write("Class probabilities:")
            st.json(prob_dict)

            prob_df = pd.DataFrame(
                {
                    "CSAT Score": [str(c) for c in classes],
                    "Probability": probs,
                }
            )

            st.subheader("Prediction Confidence")
            st.bar_chart(prob_df.set_index("CSAT Score"))

            # 9. Processed input preview
            with st.expander("Show Processed Input Record"):
                st.dataframe(df, use_container_width=True)

            # 10. Save app prediction log for reporting use
            append_prediction_log(df, pred, probs)

            st.caption(f"Prediction logged to: {APP_LOG_PATH}")

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.exception(e)


# =========================================================
# Entry point
# =========================================================
if __name__ == "__main__":
    main()