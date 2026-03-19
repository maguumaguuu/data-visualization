import streamlit as st
import pandas as pd
from datetime import datetime

st.title("Personal Finance Tracker")

# Initialize session state
if 'transactions' not in st.session_state:
    st.session_state.transactions = []

# Add transaction form
with st.form("transaction_form"):
    st.subheader("Add New Transaction")
    amount = st.number_input("Amount", min_value=0.0)
    category = st.selectbox("Category", ["Food", "Transport", "Entertainment", "Bills", "Other"])
    date = st.date_input("Date")
    notes = st.text_input("Notes")
    
    if st.form_submit_button("Add Transaction"):
        st.session_state.transactions.append({
            "date": date,
            "amount": amount,
            "category": category,
            "notes": notes
        })
        st.success("Transaction added!")

# Show transactions and analytics
if st.session_state.transactions:
    df = pd.DataFrame(st.session_state.transactions)
    
    # Summary metrics
    total_spent = df['amount'].sum()
    st.metric("Total Spent", f"${total_spent:.2f}")
    
    # Category breakdown
    st.subheader("Spending by Category")
    category_totals = df.groupby('category')['amount'].sum()
    st.bar_chart(category_totals)
