import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import io

st.set_page_config(page_title="Data Analysis Dashboard", layout="wide")

st.markdown("# 📊 Interactive Data Analysis Dashboard")

# Sidebar for file upload
with st.sidebar:
    st.header("⚙️ Settings")
    uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'])
    if uploaded_file:
        st.success("✅ File uploaded successfully!")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    # Main tabs - Core 6 features
    tabs = st.tabs(["📋 Overview", "📈 Visualization", "📊 Statistics", "🧹 Data Cleaning", 
                     "🔍 Filters", "📥 Download"])
    
    # ===== TAB 1: OVERVIEW =====
    with tabs[0]:
        st.subheader("Dataset Overview")
        
        # Row, column, and missing value counts
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Rows", f"{df.shape[0]:,}")
        with col2:
            st.metric("📋 Total Columns", df.shape[1])
        with col3:
            st.metric("⚠️ Missing Values", df.isnull().sum().sum())
        with col4:
            st.metric("🔄 Duplicates", df.duplicated().sum())
        
        st.divider()
        
        # Detailed column information table with data type detection
        st.subheader("Column Details & Data Types")
        col_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.values,
            "Non-Null Count": df.count().values,
            "Null Count": df.isnull().sum().values,
            "Unique Values": [df[col].nunique() for col in df.columns]
        })
        st.dataframe(col_info, use_container_width=True)
        
        st.divider()
        
        # Data preview
        st.subheader("Data Preview")
        preview_rows = st.slider("Number of rows to preview", 1, 50, 10)
        st.dataframe(df.head(preview_rows), use_container_width=True)
    
    # ===== TAB 2: VISUALIZATION =====
    with tabs[1]:
        st.subheader("Interactive Data Visualization")
        
        # Dynamic axis selection
        col1, col2, col3 = st.columns(3)
        with col1:
            plot_type = st.selectbox("Select Plot Type", 
                ["Line", "Bar", "Scatter", "Histogram", "Box Plot", "Heatmap", "Pie Chart"])
        with col2:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            x_axis = st.selectbox("Select X-axis", df.columns)
        with col3:
            if plot_type not in ["Heatmap", "Pie Chart"]:
                y_axis = st.selectbox("Select Y-axis", numeric_cols if numeric_cols else df.columns)
        
        # Create visualizations - 7 plot types
        try:
            if plot_type == "Line":
                fig = px.line(df, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}", markers=True)
            elif plot_type == "Bar":
                fig = px.bar(df, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}")
            elif plot_type == "Scatter":
                fig = px.scatter(df, x=x_axis, y=y_axis, title=f"{y_axis} vs {x_axis}", trendline="ols")
            elif plot_type == "Histogram":
                fig = px.histogram(df, x=x_axis, title=f"Distribution of {x_axis}", nbins=30)
            elif plot_type == "Box Plot":
                fig = px.box(df, y=y_axis, title=f"Box Plot of {y_axis}")
            elif plot_type == "Pie Chart":
                fig = px.pie(df, names=x_axis, title=f"Distribution of {x_axis}")
            elif plot_type == "Heatmap":
                # Correlation heatmap for numeric columns
                corr_matrix = df.select_dtypes(include=[np.number]).corr()
                fig = go.Figure(data=go.Heatmap(z=corr_matrix.values, 
                    x=corr_matrix.columns, y=corr_matrix.columns, colorscale='RdBu'))
                fig.update_layout(title="Correlation Heatmap")
            
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error creating plot: {e}")
    
    # ===== TAB 3: STATISTICS =====
    with tabs[2]:
        st.subheader("Statistical Analysis")
        
        # Descriptive statistics summary
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Summary Statistics")
            st.dataframe(df.describe().T, use_container_width=True)
        
        # Correlation matrix
        with col2:
            st.subheader("Correlation Matrix")
            numeric_df = df.select_dtypes(include=[np.number])
            if len(numeric_df.columns) > 1:
                st.dataframe(numeric_df.corr(), use_container_width=True)
            else:
                st.info("Need at least 2 numeric columns for correlation")
        
        st.divider()
        
        # Per-column detailed stats
        st.subheader("Column-wise Analysis")
        selected_col = st.selectbox("Select column for detailed stats", df.columns)
        
        col_stats = {
            "Data Type": str(df[selected_col].dtype),
            "Unique Values": df[selected_col].nunique(),
            "Missing Count": df[selected_col].isnull().sum(),
            "Missing %": f"{(df[selected_col].isnull().sum()/len(df)*100):.2f}%"
        }
        
        # Mean, median, std dev, min, max for numeric columns
        if df[selected_col].dtype in [np.float64, np.int64]:
            col_stats.update({
                "Mean": f"{df[selected_col].mean():.2f}",
                "Median": f"{df[selected_col].median():.2f}",
                "Std Dev": f"{df[selected_col].std():.2f}",
                "Min": f"{df[selected_col].min():.2f}",
                "Max": f"{df[selected_col].max():.2f}"
            })
        
        st.json(col_stats)
    
    # ===== TAB 4: DATA CLEANING =====
    with tabs[3]:
        st.subheader("Data Cleaning & Quality Tools")
        
        # Remove duplicates
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧹 Remove Duplicates"):
                before = len(df)
                df = df.drop_duplicates()
                removed = before - len(df)
                st.success(f"✅ Removed {removed} duplicate rows")
        
        # Outlier detection using IQR method
        with col2:
            if st.button("⚠️ Detect Outliers (IQR Method)"):
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                outlier_found = False
                for col in numeric_cols:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
                    if len(outliers) > 0:
                        st.warning(f"⚠️ Column '{col}': Found {len(outliers)} outliers")
                        outlier_found = True
                if not outlier_found:
                    st.success("✅ No outliers detected!")
        
        st.divider()
        
        # Handle missing values with multiple methods
        st.subheader("Handle Missing Values")
        missing_cols = [col for col in df.columns if df[col].isnull().sum() > 0]
        
        if missing_cols:
            col1, col2 = st.columns(2)
            with col1:
                missing_col = st.selectbox("Select column with missing values", missing_cols)
            with col2:
                fill_method = st.selectbox("Select fill method", 
                    ["Drop", "Forward Fill", "Mean", "Median", "Custom Value"])
            
            if st.button("Apply"):
                if fill_method == "Drop":
                    df = df.dropna(subset=[missing_col])
                    st.success("✅ Missing values dropped")
                elif fill_method == "Forward Fill":
                    df[missing_col] = df[missing_col].fillna(method='ffill')
                    st.success("✅ Values forward filled")
                elif fill_method == "Mean":
                    if df[missing_col].dtype in [np.float64, np.int64]:
                        df[missing_col] = df[missing_col].fillna(df[missing_col].mean())
                        st.success("✅ Filled with mean value")
                    else:
                        st.error("Can only use Mean on numeric columns")
                elif fill_method == "Median":
                    if df[missing_col].dtype in [np.float64, np.int64]:
                        df[missing_col] = df[missing_col].fillna(df[missing_col].median())
                        st.success("✅ Filled with median value")
                    else:
                        st.error("Can only use Median on numeric columns")
                elif fill_method == "Custom Value":
                    custom_val = st.text_input("Enter custom value to fill")
                    if st.button("Fill with custom value"):
                        df[missing_col] = df[missing_col].fillna(custom_val)
                        st.success(f"✅ Filled with '{custom_val}'")
        else:
            st.success("✅ No missing values found in dataset!")
    
    # ===== TAB 5: FILTERS =====
    with tabs[4]:
        st.subheader("Filter Data")
        
        # Range filtering for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            st.subheader("Numeric Column Filtering")
            filter_col = st.selectbox("Select numeric column", numeric_cols)
            min_val, max_val = st.slider(
                f"Select range for {filter_col}",
                float(df[filter_col].min()),
                float(df[filter_col].max()),
                (float(df[filter_col].min()), float(df[filter_col].max()))
            )
            filtered_df = df[(df[filter_col] >= min_val) & (df[filter_col] <= max_val)]
            st.write(f"**Live row count: {len(filtered_df)} rows** (filtered from {len(df)} total)")
            st.dataframe(filtered_df, use_container_width=True)
        
        st.divider()
        
        # Multi-select filtering for categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if categorical_cols:
            st.subheader("Categorical Column Filtering")
            cat_col = st.selectbox("Select categorical column", categorical_cols)
            selected_values = st.multiselect("Select values", sorted(df[cat_col].unique()))
            
            if selected_values:
                filtered_df = df[df[cat_col].isin(selected_values)]
                st.write(f"**Live row count: {len(filtered_df)} rows** (filtered from {len(df)} total)")
                st.dataframe(filtered_df, use_container_width=True)
    
    # ===== TAB 6: DOWNLOAD =====
    with tabs[5]:
        st.subheader("Download Data")
        
        col1, col2, col3 = st.columns(3)
        
        # CSV export
        with col1:
            st.download_button(
                label="📥 Download as CSV",
                data=df.to_csv(index=False),
                file_name="processed_data.csv",
                mime="text/csv"
            )
        
        # Excel export
        with col2:
            try:
                excel_buffer = io.BytesIO()
                df.to_excel(excel_buffer, index=False)
                excel_buffer.seek(0)
                st.download_button(
                    label="📥 Download as Excel",
                    data=excel_buffer.getvalue(),
                    file_name="processed_data.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
            except:
                st.info("Excel export requires openpyxl library")
        
        # JSON export
        with col3:
            st.download_button(
                label="📥 Download as JSON",
                data=df.to_json(),
                file_name="processed_data.json",
                mime="application/json"
            )
else:
    st.info("👆 Please upload a CSV file to get started")

