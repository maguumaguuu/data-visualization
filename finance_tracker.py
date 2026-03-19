import gradio as gr
import pandas as pd
from datetime import datetime

def add_transaction(amount, category, date, notes, transactions_state):
    # Avoid errors if inputs are somehow missing
    if amount is None or amount == "":
        amount = 0.0
        
    new_txn = {
        "date": str(date),
        "amount": float(amount),
        "category": category,
        "notes": notes
    }
    
    updated_txns = transactions_state + [new_txn]
    
    # Create DataFrame for outputs
    df = pd.DataFrame(updated_txns)
    
    # Summary metrics
    total_spent = df['amount'].sum()
    total_spent_text = f"## Total Spent: ${total_spent:.2f}"
    
    # Category breakdown
    category_totals = df.groupby('category', as_index=False)['amount'].sum()
    
    # Return updated state and UI components
    return updated_txns, df, total_spent_text, category_totals

with gr.Blocks(title="Personal Finance Tracker", theme=gr.themes.Base()) as demo:
    gr.Markdown("# 💰 Personal Finance Tracker")
    
    transactions_state = gr.State([])
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Add New Transaction")
            amount = gr.Number(label="Amount", minimum=0.0, value=0.0)
            category = gr.Dropdown(choices=["Food", "Transport", "Entertainment", "Bills", "Other"], label="Category", value="Food")
            
            # Textbox for date
            date = gr.Textbox(label="Date", placeholder="YYYY-MM-DD", value=datetime.today().strftime("%Y-%m-%d"))
            notes = gr.Textbox(label="Notes")
            
            add_btn = gr.Button("Add Transaction", variant="primary")
            
        with gr.Column(scale=2):
            gr.Markdown("### Tracker and Analytics")
            total_spent_display = gr.Markdown("## Total Spent: $0.00")
            
            with gr.Tabs():
                with gr.Tab("Transactions Record"):
                    transactions_table = gr.Dataframe(headers=["date", "amount", "category", "notes"], datatype=["str", "number", "str", "str"])
                with gr.Tab("Spending by Category"):
                    category_chart = gr.BarPlot(x="category", y="amount", tooltip=["category", "amount"], title="Spending by Category", y_title="Amount ($)", x_title="Category", height=300)

    add_btn.click(
        fn=add_transaction,
        inputs=[amount, category, date, notes, transactions_state],
        outputs=[transactions_state, transactions_table, total_spent_display, category_chart]
    )

if __name__ == "__main__":
    demo.launch()
