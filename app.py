import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="RetailGuard", layout="wide")

# Load the saved model and stats created by 2_train.py
try:
    model = joblib.load("retailguard_model.joblib")
    info = joblib.load("model_info.joblib")
except FileNotFoundError:
    st.error("Model files not found. Run `python 2_train.py` first.")
    st.stop()

st.title("RetailGuard: Customer Purchase Predictor")
st.write(
    "Predict how likely an online shopper is to buy based on browsing behavior, "
    "and explore a simple marketing revenue estimate."
)

# Top summary numbers
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Unique Sessions", f"{info['total_rows']:,}")
col_b.metric("Avg Purchase Rate", f"{info['conversion_rate'] * 100:.1f}%")
col_c.metric("Winning Model", info["model_name"])
col_d.metric("Model ROC-AUC", f"{info['roc_auc']:.3f}")

st.divider()

# Part 1: Predict one shopper
st.header("1. Predict a Single Shopper")
st.write("Adjust the shopper details below, then click **Predict Purchase Intent**.")

with st.form("shopper_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        admin_pages = st.number_input("Admin pages viewed (account/info)", min_value=0, value=2)
        admin_time = st.number_input("Time on admin pages (seconds)", min_value=0.0, value=45.0)
        info_pages = st.number_input("Info pages viewed (about/FAQ)", min_value=0, value=0)
        info_time = st.number_input("Time on info pages (seconds)", min_value=0.0, value=0.0)
        prod_pages = st.number_input("Product pages viewed", min_value=0, value=20)
        prod_time = st.number_input("Time on product pages (seconds)", min_value=0.0, value=600.0)

    with c2:
        # Bounce/Exit rates in this dataset range from 0.0 to 0.2
        bounce = st.slider("Bounce Rate (left immediately)", 0.0, 0.2, 0.01, step=0.005, format="%.3f")
        exit_rate = st.slider("Exit Rate (left from page)", 0.0, 0.2, 0.03, step=0.005, format="%.3f")
        page_val = st.number_input("Page Value (avg value of pages visited)", min_value=0.0, value=10.0)
        special_day = st.slider("Near a holiday/special day? (0 = no, 1 = very close)", 0.0, 1.0, 0.0, step=0.2)
        month_idx = info["months"].index("Nov") if "Nov" in info["months"] else 0
        month = st.selectbox("Month", info["months"], index=month_idx)
        weekend = st.checkbox("Visited on a weekend?", value=False)

    with c3:
        visitor = st.selectbox("Visitor Type", info["visitor_types"])
        os_code = st.selectbox("Operating System code", info["operating_systems"])
        browser_code = st.selectbox("Browser code", info["browsers"])
        region_code = st.selectbox("Region code", info["regions"])
        traffic_code = st.selectbox("Traffic Type code", info["traffic_types"])

    submitted = st.form_submit_button("Predict Purchase Intent")

if submitted:
    # Column names match the original CSV columns
    shopper = pd.DataFrame(
        [
            {
                "Administrative": admin_pages,
                "Administrative_Duration": admin_time,
                "Informational": info_pages,
                "Informational_Duration": info_time,
                "ProductRelated": prod_pages,
                "ProductRelated_Duration": prod_time,
                "BounceRates": bounce,
                "ExitRates": exit_rate,
                "PageValues": page_val,
                "SpecialDay": special_day,
                "Month": month,
                "OperatingSystems": os_code,
                "Browser": browser_code,
                "Region": region_code,
                "TrafficType": traffic_code,
                "VisitorType": visitor,
                "Weekend": int(weekend),
            }
        ]
    )

    prob = float(model.predict_proba(shopper)[0, 1])

    if prob >= 0.65:
        tier = "Ready to Buy"
        advice = "Keep checkout smooth (e.g., free-shipping reminder). Avoid big discounts that reduce profit."
    elif prob >= 0.25:
        tier = "Persuadable (Best Target)"
        advice = "Offer a small incentive (like a 5–10% coupon or exit-intent popup) to encourage checkout."
    else:
        tier = "Low Intent (Just Browsing)"
        advice = "Skip paid discounts. Offer a free newsletter signup or helpful guide instead."

    r1, r2 = st.columns(2)
    r1.metric("Chance of Purchase", f"{prob * 100:.1f}%")
    r2.metric("Customer Group", tier)
    st.info(f"**Suggested Action:** {advice}")

st.divider()

# Part 2: Revenue scenario estimator
st.header("2. Simple Revenue Estimator")
st.caption(
    "Note: The Kaggle dataset does not contain real prices or ad campaign tests, "
    "so this calculator shows an illustrative 'what-if' scenario on the test shoppers."
)

s1, s2, s3, s4 = st.columns(4)
aov = s1.slider("Assumed Avg Order Value", 20, 300, 80, step=5)
ad_cost = s2.slider("Ad / Outreach Cost per Shopper", 0.0, 5.0, 0.5, step=0.1)
discount_pct = s3.slider("Coupon Discount (%)", 0, 30, 10, step=1) / 100.0
lift_pct = s4.slider("Assumed Extra Lift (%)", 0, 50, 20, step=5) / 100.0

low_cut, high_cut = st.slider(
    "Target shoppers with purchase chance between:", 0.0, 1.0, (0.25, 0.65), step=0.05
)

probs = np.array(info["test_probs"])
mask = (probs >= low_cut) & (probs <= high_cut)
targeted = probs[mask]

if len(targeted) == 0:
    st.warning("No shoppers fall in that range. Widen the slider above.")
else:
    extra_prob = np.minimum(1.0 - targeted, targeted * lift_pct)
    base_rev = float(np.sum(targeted * aov))
    new_rev_gross = float(np.sum((targeted + extra_prob) * aov))
    discount_cost = new_rev_gross * discount_pct
    outreach_cost = len(targeted) * ad_cost
    est_net_profit = (new_rev_gross - discount_cost - outreach_cost) - base_rev

    m1, m2, m3 = st.columns(3)
    m1.metric("Shoppers Targeted", f"{len(targeted):,} of {len(probs):,}")
    m2.metric("Est. Extra Orders", f"{np.sum(extra_prob):.1f}")
    m3.metric("Est. Net Profit Change", f"{est_net_profit:,.2f}")