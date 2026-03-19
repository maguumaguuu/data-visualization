import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import tempfile

def load_data(file_obj):
    if file_obj is None:
        return None, gr.update(visible=False), gr.update(visible=True)
    try:
        df = pd.read_csv(file_obj.name)
        return df, gr.update(visible=True), gr.update(visible=False)
    except Exception as e:
        return None, gr.update(visible=False), gr.update(value=f"Error loading file: {e}", visible=True)

# Overview tab
def get_overview(df):
    if df is None:
        return "", "", "", "", None, None
    total_rows = f"{df.shape[0]:,}"
    total_cols = str(df.shape[1])
    missing_vals = str(df.isnull().sum().sum())
    duplicates = str(df.duplicated().sum())
    
    col_info = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.count().values,
        "Null Count": df.isnull().sum().values,
        "Unique Values": [df[col].nunique() for col in df.columns]
    })
    
    preview = df.head(10)
    
    return total_rows, total_cols, missing_vals, duplicates, col_info, preview

def update_preview(df, num_rows):
    if df is None: return None
    return df.head(int(num_rows))

# Visualization
def update_axes_choices(df, plot_type):
    if df is None: return gr.update(), gr.update()
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()
    
    x_choices = all_cols
    if plot_type in ["Heatmap", "Pie Chart"]:
        y_visible = False
        y_choices = []
    else:
        y_visible = True
        y_choices = numeric_cols if numeric_cols else all_cols
        
    return gr.update(choices=x_choices, value=x_choices[0] if x_choices else None), \
           gr.update(choices=y_choices, value=y_choices[0] if y_choices else None, visible=y_visible)

def create_plot(df, plot_type, x_axis, y_axis):
    if df is None or not x_axis: return None
    
    try:
        if plot_type == "Line" and y_axis:
            fig = px.line(df, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}", markers=True)
        elif plot_type == "Bar" and y_axis:
            fig = px.bar(df, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}")
        elif plot_type == "Scatter" and y_axis:
            fig = px.scatter(df, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}", trendline="ols")
        elif plot_type == "Histogram":
            fig = px.histogram(df, x=x_axis, title=f"Distribution of {x_axis}", nbins=30)
        elif plot_type == "Box Plot" and y_axis:
            fig = px.box(df, y=y_axis, title=f"Box Plot of {y_axis}")
        elif plot_type == "Pie Chart":
            fig = px.pie(df, names=x_axis, title=f"Distribution of {x_axis}")
        elif plot_type == "Heatmap":
            corr_matrix = df.select_dtypes(include=[np.number]).corr()
            fig = go.Figure(data=go.Heatmap(z=corr_matrix.values, 
                x=corr_matrix.columns, y=corr_matrix.columns, colorscale='RdBu'))
            fig.update_layout(title="Correlation Heatmap")
        else:
            return None
            
        fig.update_layout(height=500)
        return fig
    except Exception as e:
        return None

# Stats tab
def get_stats(df):
    if df is None: return None, None, gr.update()
    
    desc = df.describe().T.reset_index().rename(columns={"index": "Column"})
    
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 1:
        corr = numeric_df.corr().reset_index().rename(columns={"index": "Variables"})
    else:
        corr = pd.DataFrame([{"Message": "Need at least 2 numeric columns"}])
        
    return desc, corr, gr.update(choices=df.columns.tolist(), value=df.columns[0])

def get_col_stats(df, col):
    if df is None or not col: return "{}"
    
    stats = {
        "Data Type": str(df[col].dtype),
        "Unique Values": int(df[col].nunique()),
        "Missing Count": int(df[col].isnull().sum()),
        "Missing %": f"{(df[col].isnull().sum()/len(df)*100):.2f}%"
    }
    
    if df[col].dtype in [np.float64, np.int64]:
        stats.update({
            "Mean": round(float(df[col].mean()), 2) if pd.notnull(df[col].mean()) else None,
            "Median": round(float(df[col].median()), 2) if pd.notnull(df[col].median()) else None,
            "Std Dev": round(float(df[col].std()), 2) if pd.notnull(df[col].std()) else None,
            "Min": round(float(df[col].min()), 2) if pd.notnull(df[col].min()) else None,
            "Max": round(float(df[col].max()), 2) if pd.notnull(df[col].max()) else None
        })
        
    import json
    return json.dumps(stats, indent=2)

# Data Cleaning
def remove_dups(df):
    if df is None: return df, "No data"
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    return df, f"✅ Removed {removed} duplicate rows"

def detect_outliers(df):
    if df is None: return "No data"
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outlier_found = False
    msgs = []
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
        if len(outliers) > 0:
            msgs.append(f"⚠️ Column '{col}': Found {len(outliers)} outliers")
            outlier_found = True
    if not outlier_found:
        return "✅ No outliers detected!"
    return "\n".join(msgs)

def fill_missing(df, col, method, custom_val):
    if df is None or not col: return df, "No data"
    try:
        if method == "Drop":
            df = df.dropna(subset=[col])
            msg = "✅ Missing values dropped"
        elif method == "Forward Fill":
            df[col] = df[col].fillna(method='ffill')
            msg = "✅ Values forward filled"
        elif method == "Mean":
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].mean())
                msg = "✅ Filled with mean value"
            else:
                msg = "Error: Can only use Mean on numeric columns"
        elif method == "Median":
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
                msg = "✅ Filled with median value"
            else:
                msg = "Error: Can only use Median on numeric columns"
        elif method == "Custom Value":
            # Attempt to cast custom_val to column type if possible
            df[col] = df[col].fillna(custom_val)
            msg = f"✅ Filled with '{custom_val}'"
        return df, msg
    except Exception as e:
        return df, f"Error: {e}"

def update_clean_choices(df):
    if df is None: return gr.update()
    missing_cols = [col for col in df.columns if df[col].isnull().sum() > 0]
    if missing_cols:
        return gr.update(choices=missing_cols, value=missing_cols[0])
    return gr.update(choices=[], value=None)

# Filters
def update_filter_choices(df):
    if df is None: return gr.update(), gr.update()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    return gr.update(choices=num_cols, value=num_cols[0] if num_cols else None), \
           gr.update(choices=cat_cols, value=cat_cols[0] if cat_cols else None)

def cat_filter_setup(df, col):
    if df is None or not col: return gr.update()
    uniques = sorted(df[col].astype(str).unique().tolist())
    return gr.update(choices=uniques, value=[])

def apply_cat_filter(df, col, vals):
    if df is None or not col or not vals: return df, f"**Live row count: {len(df) if df is not None else 0} rows**"
    filtered = df[df[col].astype(str).isin(vals)]
    return filtered, f"**Live row count: {len(filtered)} rows** (filtered from {len(df)} total)"

# Download
def generate_downloads(df):
    if df is None: return None, None, None
    csv_path = tempfile.NamedTemporaryFile(delete=False, suffix=".csv").name
    excel_path = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx").name
    json_path = tempfile.NamedTemporaryFile(delete=False, suffix=".json").name
    
    df.to_csv(csv_path, index=False)
    try:
        df.to_excel(excel_path, index=False)
    except:
        excel_path = None # Might fail if openpyxl not installed
    df.to_json(json_path)
    
    return csv_path, excel_path, json_path

with gr.Blocks(title="Data Analysis Dashboard", theme=gr.themes.Base()) as demo:
    gr.Markdown("# 📊 Interactive Data Analysis Dashboard")
    
    df_state = gr.State(None)
    
    with gr.Row():
        file_input = gr.File(label="⚙️ Settings: Upload your CSV file", file_types=[".csv"])
        
    error_box = gr.Markdown(visible=False)
    
    with gr.Tabs(visible=False) as main_tabs:
        with gr.Tab("📋 Overview"):
            gr.Markdown("### Dataset Overview")
            with gr.Row():
                tot_rows = gr.Textbox(label="📊 Total Rows")
                tot_cols = gr.Textbox(label="📋 Total Columns")
                miss_vals = gr.Textbox(label="⚠️ Missing Values")
                dupes = gr.Textbox(label="🔄 Duplicates")
                
            gr.Markdown("### Column Details & Data Types")
            col_info_df = gr.Dataframe()
            
            gr.Markdown("### Data Preview")
            prev_rows_slider = gr.Slider(minimum=1, maximum=50, value=10, step=1, label="Number of rows to preview")
            preview_df = gr.Dataframe()
            
        with gr.Tab("📈 Visualization"):
            gr.Markdown("### Interactive Data Visualization")
            with gr.Row():
                plot_type = gr.Dropdown(choices=["Line", "Bar", "Scatter", "Histogram", "Box Plot", "Heatmap", "Pie Chart"], value="Line", label="Select Plot Type")
                x_axis = gr.Dropdown(label="Select X-axis")
                y_axis = gr.Dropdown(label="Select Y-axis")
                
            plot_output = gr.Plot()
            
        with gr.Tab("📊 Statistics"):
            gr.Markdown("### Statistical Analysis")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Summary Statistics")
                    sum_stats = gr.Dataframe()
                with gr.Column():
                    gr.Markdown("#### Correlation Matrix")
                    corr_matrix = gr.Dataframe()
                    
            gr.Markdown("### Column-wise Analysis")
            stat_col = gr.Dropdown(label="Select column for detailed stats")
            col_stat_json = gr.JSON()
            
        with gr.Tab("🧹 Data Cleaning"):
            gr.Markdown("### Data Cleaning & Quality Tools")
            with gr.Row():
                with gr.Column():
                    dedup_btn = gr.Button("🧹 Remove Duplicates")
                    dedup_msg = gr.Markdown()
                with gr.Column():
                    outlier_btn = gr.Button("⚠️ Detect Outliers (IQR Method)")
                    outlier_msg = gr.Markdown()
                    
            gr.Markdown("### Handle Missing Values")
            with gr.Row():
                miss_col = gr.Dropdown(label="Select column with missing values")
                fill_meth = gr.Dropdown(choices=["Drop", "Forward Fill", "Mean", "Median", "Custom Value"], value="Drop", label="Select fill method")
                custom_val = gr.Textbox(label="Enter custom value")
                apply_fill_btn = gr.Button("Apply")
            fill_msg = gr.Markdown()
            
        with gr.Tab("🔍 Filters"):
            gr.Markdown("### Filter Data")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Numeric Column Filtering")
                    num_col = gr.Dropdown(label="Select numeric column")
                    num_min = gr.Number(label="Min")
                    num_max = gr.Number(label="Max")
                    num_filt_df = gr.Dataframe()
                    num_filt_msg = gr.Markdown()
                with gr.Column():
                    gr.Markdown("#### Categorical Column Filtering")
                    cat_col = gr.Dropdown(label="Select categorical column")
                    cat_vals = gr.Dropdown(multiselect=True, label="Select values")
                    cat_filt_df = gr.Dataframe()
                    cat_filt_msg = gr.Markdown()
                    
        with gr.Tab("📥 Download"):
            gr.Markdown("### Download Data")
            with gr.Row():
                dl_csv = gr.File(label="📥 Download as CSV")
                dl_xl = gr.File(label="📥 Download as Excel")
                dl_json = gr.File(label="📥 Download as JSON")
                
    # Event wiring
    def on_upload(f):
        df, tabs_up, err_up = load_data(f)
        return df, tabs_up, err_up
        
    file_input.change(on_upload, inputs=file_input, outputs=[df_state, main_tabs, error_box]).then(
        get_overview, inputs=df_state, outputs=[tot_rows, tot_cols, miss_vals, dupes, col_info_df, preview_df]
    ).then(
        update_axes_choices, inputs=[df_state, plot_type], outputs=[x_axis, y_axis]
    ).then(
        get_stats, inputs=df_state, outputs=[sum_stats, corr_matrix, stat_col]
    ).then(
        update_clean_choices, inputs=df_state, outputs=miss_col
    ).then(
        update_filter_choices, inputs=df_state, outputs=[num_col, cat_col]
    ).then(
        generate_downloads, inputs=df_state, outputs=[dl_csv, dl_xl, dl_json]
    )
    
    # Overview bindings
    prev_rows_slider.change(update_preview, inputs=[df_state, prev_rows_slider], outputs=preview_df)
    
    # Viz bindings
    plot_type.change(update_axes_choices, inputs=[df_state, plot_type], outputs=[x_axis, y_axis])
    x_axis.change(create_plot, inputs=[df_state, plot_type, x_axis, y_axis], outputs=plot_output)
    y_axis.change(create_plot, inputs=[df_state, plot_type, x_axis, y_axis], outputs=plot_output)
    plot_type.change(create_plot, inputs=[df_state, plot_type, x_axis, y_axis], outputs=plot_output)
    
    # Stats bindings
    stat_col.change(get_col_stats, inputs=[df_state, stat_col], outputs=col_stat_json)
    
    # Clean bindings
    dedup_btn.click(remove_dups, inputs=df_state, outputs=[df_state, dedup_msg]).then(
        get_overview, inputs=df_state, outputs=[tot_rows, tot_cols, miss_vals, dupes, col_info_df, preview_df]
    )
    outlier_btn.click(detect_outliers, inputs=df_state, outputs=outlier_msg)
    apply_fill_btn.click(fill_missing, inputs=[df_state, miss_col, fill_meth, custom_val], outputs=[df_state, fill_msg]).then(
        get_overview, inputs=df_state, outputs=[tot_rows, tot_cols, miss_vals, dupes, col_info_df, preview_df]
    ).then(
        update_clean_choices, inputs=df_state, outputs=miss_col
    )
    
    # Filter bindings
    def set_min_max(df, c):
        if df is not None and c:
            return float(df[c].min()), float(df[c].max())
        return 0, 0
        
    num_col.change(set_min_max, inputs=[df_state, num_col], outputs=[num_min, num_max])
    
    def apply_n_filt(df, c, n_min, n_max):
        if df is None or not c: return None, ""
        f_df = df[(df[c] >= n_min) & (df[c] <= n_max)]
        return f_df, f"**Live row count: {len(f_df)} rows**"
        
    num_min.change(apply_n_filt, inputs=[df_state, num_col, num_min, num_max], outputs=[num_filt_df, num_filt_msg])
    num_max.change(apply_n_filt, inputs=[df_state, num_col, num_min, num_max], outputs=[num_filt_df, num_filt_msg])
    
    cat_col.change(cat_filter_setup, inputs=[df_state, cat_col], outputs=cat_vals)
    cat_vals.change(apply_cat_filter, inputs=[df_state, cat_col, cat_vals], outputs=[cat_filt_df, cat_filt_msg])

if __name__ == "__main__":
    demo.launch()
