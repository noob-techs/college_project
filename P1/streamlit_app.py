# -*- coding: utf-8 -*-
"""
==================================================================
STEP 7: INTERACTIVE STREAMLIT DASHBOARD
==================================================================
Career Placement Forecasting System - Interactive Web Application

This dashboard provides:
✓ Student profile input form
✓ AI-powered placement predictions
✓ Personalized recommendations
✓ Interactive data visualizations
✓ Model performance analytics
✓ Dataset statistics and insights

Run: streamlit run streamlit_app.py

==================================================================
"""

import os
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

from predict import (
    predict_placement,
    get_recommendations,
    calculate_readiness_score,
    load_preprocessing_objects,
    load_model,
)


# ====================================================================
# PAGE CONFIGURATION
# ====================================================================

st.set_page_config(
    page_title="Career Placement Forecaster",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ====================================================================
# CUSTOM CSS STYLING
# ====================================================================

st.markdown("""
<style>
    /* General styling */
    html, body, [class*="css"] {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0f2027, #203a43, #2c5364);
    }
    
    [data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 14px;
        margin-bottom: 1.4rem;
        border-left: 5px solid #e94560;
    }
    
    .main-header h1 {
        color: #ffffff;
        font-size: 2rem;
        margin: 0;
        font-weight: 700;
    }
    
    .main-header p {
        color: #a0a0b0;
        font-size: 0.95rem;
        margin: 0.3rem 0 0;
    }
    
    /* Info boxes */
    .tip-box {
        background: #f8f9ff;
        border-left: 4px solid #3f51b5;
        border-radius: 6px;
        padding: 0.7rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    
    /* Domain badges */
    .domain-badge {
        display: inline-block;
        background: #e3f2fd;
        color: #1565c0;
        border-radius: 20px;
        padding: 0.35rem 1rem;
        margin: 0.3rem;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    /* Score boxes */
    .score-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem 0;
    }
    
</style>
""", unsafe_allow_html=True)


# ====================================================================
# SESSION STATE & CACHING
# ====================================================================

@st.cache_resource
def load_all_models():
    """Load model and preprocessing objects once."""
    try:
        scaler, encoders, feature_columns = load_preprocessing_objects()
        model = load_model()
        return model, scaler, encoders, feature_columns
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please run the setup steps first!")
        st.stop()


@st.cache_data
def load_dataset():
    """Load dataset for statistics."""
    try:
        df = pd.read_csv("dataset.csv")
        return df
    except FileNotFoundError:
        st.warning("Dataset not found. Please run dataset_generation.py first.")
        return None


# ====================================================================
# HEADER & TITLE
# ====================================================================

st.markdown("""
<div class="main-header">
    <h1>🎓 Career Placement Forecasting System</h1>
    <p>AI-Driven Predictive Analytics • Machine Learning • Personalized Recommendations</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ====================================================================
# MAIN APP LOGIC
# ====================================================================

def main():
    """Main application function."""
    
    # Load model and preprocessing objects
    model, scaler, encoders, feature_columns = load_all_models()
    df = load_dataset()
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔮 Prediction", "📊 Data Insights", "📈 Model Performance", "ℹ️ About"]
    )
    
    # ====================================================================
    # TAB 1: PREDICTION
    # ====================================================================
    
    with tab1:
        st.subheader("🎯 Student Profile & Placement Prediction")
        
        # Two column layout for input
        col_input, col_predict = st.columns([1, 1])
        
        with col_input:
            st.markdown("### 👤 Enter Student Information")
            
            # Personal Information
            st.markdown("#### Personal Information")
            name = st.text_input("Full Name", placeholder="e.g., Priya Sharma", key="name")
            
            col_age, col_gender = st.columns(2)
            with col_age:
                age = st.slider("Age", 18, 30, 22, key="age")
            with col_gender:
                gender = st.radio("Gender", ["Male", "Female"], horizontal=True, key="gender")
            
            stream = st.selectbox(
                "Stream",
                ["Science", "Commerce", "Arts"],
                key="stream"
            )
            
            # Academic Scores
            st.markdown("#### 📚 Academic Scores")
            col_10, col_12 = st.columns(2)
            with col_10:
                tenth = st.slider("10th Percentage (%)", 40.0, 99.0, 72.0, 0.5, key="tenth")
            with col_12:
                twelfth = st.slider("12th Percentage (%)", 40.0, 99.0, 68.0, 0.5, key="twelfth")
            
            grad = st.slider("Graduation Percentage (%)", 40.0, 99.0, 65.0, 0.5, key="grad")
            
            # Skills & Experience
            st.markdown("#### 🛠️ Skills & Experience")
            
            col_tech, col_comm = st.columns(2)
            with col_tech:
                tech_skill = st.slider("Technical Skills (1-10)", 1, 10, 6, key="tech")
            with col_comm:
                comm_skill = st.slider("Communication Skills (1-10)", 1, 10, 5, key="comm")
            
            col_int, col_proj = st.columns(2)
            with col_int:
                internships = st.slider("Internships Completed", 0, 5, 1, key="intern")
            with col_proj:
                projects = st.slider("Projects Completed", 0, 10, 2, key="proj")
            
            col_cert, col_apt = st.columns(2)
            with col_cert:
                certs = st.slider("Certifications Earned", 0, 10, 1, key="cert")
            with col_apt:
                aptitude = st.slider("Aptitude Score (1-100)", 1, 100, 60, key="apt")
        
        with col_predict:
            st.markdown("### 🔍 Prediction Results")
            
            # Predict button
            if st.button("🚀 Predict Placement", use_container_width=True, type="primary"):
                # Prepare input
                user_input = {
                    "Age": age,
                    "Gender": gender,
                    "10th_Percentage": tenth,
                    "12th_Percentage": twelfth,
                    "Graduation_Percentage": grad,
                    "Stream": stream,
                    "Technical_Skills": tech_skill,
                    "Communication_Skills": comm_skill,
                    "Internships": internships,
                    "Projects": projects,
                    "Certifications": certs,
                    "Aptitude_Score": aptitude,
                }
                
                with st.spinner("🤖 Running AI assessment..."):
                    # Get prediction
                    prediction = predict_placement(
                        user_input, model, scaler, encoders, feature_columns
                    )
                    
                    # Get recommendations
                    recommendations = get_recommendations(user_input)
                
                # Display results
                prob = prediction["placement_probability"]
                status = prediction["placement_status"]
                conf = prediction["confidence"]
                readiness = recommendations["readiness_score"]
                
                placed = (status == "Placed")
                
                # Greeting
                greeting = f"Hi {name}! 👋" if name.strip() else "Assessment Result"
                st.markdown(f"## {greeting}")
                
                # Status indicator
                if placed:
                    st.success(f"✅ **PLACED** ({conf} confidence)")
                else:
                    st.error(f"❌ **NOT PLACED** ({conf} confidence)")
                
                # Key metrics
                st.markdown("#### 📊 Key Metrics")
                metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                
                with metric_col1:
                    st.metric("Status", status)
                with metric_col2:
                    st.metric("Probability", f"{prob*100:.1f}%")
                with metric_col3:
                    st.metric("Readiness", f"{readiness}/100")
                with metric_col4:
                    st.metric("Confidence", conf)
                
                # Visualizations
                st.markdown("---")
                st.markdown("#### 📈 Visualizations")
                
                viz_col1, viz_col2 = st.columns(2)
                
                # Gauge Chart
                with viz_col1:
                    st.markdown("**Placement Probability Gauge**")
                    bar_color = "#4CAF50" if placed else "#F44336"
                    
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=round(prob * 100, 1),
                        delta={"reference": 50},
                        title={"text": "Probability (%)"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": bar_color},
                            "steps": [
                                {"range": [0, 40], "color": "#ffebee"},
                                {"range": [40, 60], "color": "#fff3e0"},
                                {"range": [60, 100], "color": "#e8f5e9"},
                            ],
                            "threshold": {
                                "line": {"color": "#1a1a2e", "width": 4},
                                "thickness": 0.75,
                                "value": 50,
                            },
                        },
                    ))
                    fig_gauge.update_layout(height=280, margin=dict(t=40, b=0, l=20, r=20))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Skills Radar Chart
                with viz_col2:
                    st.markdown("**Skills Profile Radar**")
                    categories = [
                        "Technical", "Communication", "Aptitude",
                        "Internships", "Projects", "Certifications"
                    ]
                    values = [
                        tech_skill,
                        comm_skill,
                        aptitude / 10,
                        min(internships * 3.3, 10),
                        min(projects * 2, 10),
                        min(certs * 2.5, 10),
                    ]
                    
                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(
                        r=values + [values[0]],
                        theta=categories + [categories[0]],
                        fill="toself",
                        fillcolor="rgba(33,150,243,0.2)",
                        line=dict(color="#2196F3", width=2),
                        name="Your Profile",
                    ))
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                        showlegend=False,
                        height=280,
                        margin=dict(t=30, b=10, l=30, r=30),
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)
                
                # Recommendations Section
                st.markdown("---")
                st.markdown("### 💡 Personalized Recommendations")
                
                rec_col1, rec_col2 = st.columns([2, 1])
                
                with rec_col1:
                    st.markdown("#### Improvement Tips")
                    for tip in recommendations["improvement_tips"]:
                        st.markdown(f'<div class="tip-box">{tip}</div>', unsafe_allow_html=True)
                
                with rec_col2:
                    st.markdown("#### 🎯 Career Domains")
                    html = "".join(
                        f'<span class="domain-badge">{d}</span>'
                        for d in recommendations["career_domains"][:6]
                    )
                    st.markdown(html, unsafe_allow_html=True)
            
            else:
                st.info("👈 Fill in the student profile and click **Predict Placement** to see results!")
    
    # ====================================================================
    # TAB 2: DATA INSIGHTS
    # ====================================================================
    
    with tab2:
        if df is not None:
            st.subheader("📊 Dataset Analysis & Statistics")
            
            # Overview metrics
            st.markdown("#### Dataset Overview")
            placed_df = df[df["Placement_Status"] == "Placed"]
            
            overview_col1, overview_col2, overview_col3, overview_col4 = st.columns(4)
            
            with overview_col1:
                st.metric("Total Students", len(df))
            with overview_col2:
                placement_rate = len(placed_df) / len(df) * 100
                st.metric("Placed Students", len(placed_df), f"{placement_rate:.1f}%")
            with overview_col3:
                st.metric("Not Placed", len(df) - len(placed_df))
            with overview_col4:
                avg_salary = placed_df["Salary_LPA"].mean() if "Salary_LPA" in placed_df else 0
                st.metric("Avg Salary (LPA)", f"₹ {avg_salary:.2f}")
            
            # Dataset preview
            st.markdown("#### Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Charts
            chart_col1, chart_col2 = st.columns(2)
            
            # Placement by Stream
            with chart_col1:
                st.markdown("**Placement Rate by Stream**")
                stream_data = df.groupby("Stream")["Placement_Status"].apply(
                    lambda x: (x == "Placed").mean() * 100
                ).reset_index()
                stream_data.columns = ["Stream", "Placement Rate (%)"]
                
                fig_stream = px.bar(
                    stream_data,
                    x="Stream",
                    y="Placement Rate (%)",
                    color="Stream",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    height=350,
                )
                st.plotly_chart(fig_stream, use_container_width=True)
            
            # Salary Distribution
            with chart_col2:
                st.markdown("**Salary Distribution (Placed Students)**")
                if "Salary_LPA" in df.columns:
                    fig_salary = px.histogram(
                        placed_df,
                        x="Salary_LPA",
                        nbins=30,
                        color_discrete_sequence=["#2196F3"],
                        height=350,
                    )
                    st.plotly_chart(fig_salary, use_container_width=True)
            
            # Skills vs Placement
            skill_col1, skill_col2 = st.columns(2)
            
            with skill_col1:
                st.markdown("**Technical Skills vs Placement**")
                fig_tech = px.box(
                    df,
                    x="Placement_Status",
                    y="Technical_Skills",
                    color="Placement_Status",
                    color_discrete_map={"Placed": "#4CAF50", "Not Placed": "#F44336"},
                    height=350,
                )
                st.plotly_chart(fig_tech, use_container_width=True)
            
            with skill_col2:
                st.markdown("**Aptitude Score vs Placement**")
                fig_apt = px.histogram(
                    df,
                    x="Aptitude_Score",
                    color="Placement_Status",
                    nbins=25,
                    barmode="overlay",
                    opacity=0.7,
                    color_discrete_map={"Placed": "#4CAF50", "Not Placed": "#F44336"},
                    height=350,
                )
                st.plotly_chart(fig_apt, use_container_width=True)
            
            # Correlation Heatmap
            st.markdown("#### Correlation Heatmap")
            df_corr = df.copy()
            df_corr["Placement_Status"] = (df_corr["Placement_Status"] == "Placed").astype(int)
            df_corr["Gender"] = (df_corr["Gender"] == "Male").astype(int)
            df_corr["Stream"] = df_corr["Stream"].map({"Science": 2, "Commerce": 1, "Arts": 0})
            
            numeric_cols = [
                "Age", "10th_Percentage", "12th_Percentage", "Graduation_Percentage",
                "Technical_Skills", "Communication_Skills", "Internships",
                "Projects", "Certifications", "Aptitude_Score", "Placement_Status",
            ]
            
            corr_matrix = df_corr[numeric_cols].corr()
            
            fig_heatmap, ax = plt.subplots(figsize=(11, 8))
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(
                corr_matrix,
                mask=mask,
                annot=True,
                fmt=".2f",
                cmap="RdYlGn",
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                ax=ax
            )
            ax.set_title("Feature Correlation Heatmap", fontsize=12, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig_heatmap)
            plt.close()
    
    # ====================================================================
    # TAB 3: MODEL PERFORMANCE
    # ====================================================================
    
    with tab3:
        st.subheader("📈 Model Performance & Metrics")
        
        try:
            with open("best_model.pkl", "rb") as f:
                best_model = pickle.load(f)
        except FileNotFoundError:
            st.warning("Model file not found. Please run model.py first.")
            st.stop()
        
        st.info(
            "📊 Model Performance Information\n\n"
            "The system was trained on a dataset of 1200 student records with various features. "
            "Two models (Logistic Regression and Random Forest) were trained and compared."
        )
        
        # Check for performance plots
        st.markdown("#### Model Comparison Charts")
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            if os.path.exists("model_comparison.png"):
                st.image("model_comparison.png", caption="Model Comparison: Accuracy vs ROC-AUC")
        
        with col_chart2:
            if os.path.exists("roc_curves.png"):
                st.image("roc_curves.png", caption="ROC Curves")
        
        # Feature Importance
        if os.path.exists("feature_importance.png"):
            st.markdown("#### Feature Importance (Random Forest)")
            st.image("feature_importance.png", caption="Most Important Features for Placement")
    
    # ====================================================================
    # TAB 4: ABOUT
    # ====================================================================
    
    with tab4:
        st.markdown("""
        ## 📚 About This System
        
        ### Overview
        The **Career Placement Forecasting System** is an AI-driven application that predicts
        student placement outcomes and provides personalized career recommendations.
        
        ### How It Works
        1. **Data Collection**: Student profiles with academic, skill, and experience data
        2. **ML Model**: Uses machine learning (Logistic Regression & Random Forest) for predictions
        3. **Prediction**: Forecasts placement probability and status
        4. **Recommendations**: Generates personalized improvement tips and career suggestions
        
        ### Features
        ✅ Real-time placement prediction  
        ✅ Personalized recommendations  
        ✅ Interactive visualizations  
        ✅ Dataset analytics  
        ✅ Model performance metrics  
        
        ### Technologies Used
        - **Python** - Core programming language
        - **Streamlit** - Interactive web dashboard
        - **Scikit-learn** - Machine learning
        - **Pandas & NumPy** - Data processing
        - **Plotly & Matplotlib** - Visualizations
        
        ### Models Implemented
        | Model | Type | Performance |
        |-------|------|-------------|
        | Logistic Regression | Linear Classifier | Interpretable, Fast |
        | Random Forest | Ensemble | Higher Accuracy, Feature Importance |
        
        ### Getting Started
        1. Generate dataset: `python dataset_generation.py`
        2. Preprocess data: `python preprocess.py`
        3. Train models: `python model.py`
        4. Run dashboard: `streamlit run streamlit_app.py`
        
        ### Project Structure
        ```
        ├── dataset_generation.py   # Generate synthetic dataset
        ├── preprocess.py           # Data preprocessing
        ├── model.py                # Model training & evaluation
        ├── predict.py              # Prediction & recommendations
        ├── streamlit_app.py        # Interactive dashboard
        ├── dataset.csv             # Generated dataset
        ├── best_model.pkl          # Trained model
        ├── scaler.pkl              # Feature scaler
        └── encoders.pkl            # Categorical encoders
        ```
        
        ### About the Developer
        Created as a complete end-to-end machine learning project demonstrating:
        - Data generation and preprocessing
        - Model training and evaluation
        - Production-ready code structure
        - Interactive user interfaces
        
        ### Contact & Support
        For issues or questions, please refer to the project documentation.
        
        ---
        
        **Version**: 1.0.0 | **Last Updated**: 2024
        """)


# ====================================================================
# RUN APPLICATION
# ====================================================================

if __name__ == "__main__":
    main()
