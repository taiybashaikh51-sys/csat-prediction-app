import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="DeepCSAT - Ecommerce Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0B1220; color: #ffffff; }
    .main-header {
        background: linear-gradient(135deg, #1A2333, #0B1220);
        border: 1px solid rgba(249,115,22,0.3);
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 2rem;
        text-align: center;
    }
    .section-title {
        color: #F97316;
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(249,115,22,0.3);
    }
    div[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid rgba(249,115,22,0.2);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv('ecommerce_csat.csv')
    # Strip column names
    df.columns = [col.strip() for col in df.columns]
    # Fix column names with spaces
    df = df.rename(columns={
        'Agent Shift': 'Agent_Shift',
        'Tenure Bucket': 'Tenure_Bucket',
        'CSAT Score': 'CSAT_Score'
    })
    # Add Response_Time_Hours if missing
    if 'Response_Time_Hours' not in df.columns:
        if 'issue_responded' in df.columns and 'Issue_reported at' in df.columns:
            df['Issue_reported at'] = pd.to_datetime(df['Issue_reported at'], errors='coerce')
            df['issue_responded'] = pd.to_datetime(df['issue_responded'], errors='coerce')
            df['Response_Time_Hours'] = (df['issue_responded'] - df['Issue_reported at']).dt.total_seconds() / 3600
        else:
            df['Response_Time_Hours'] = np.random.uniform(0.5, 8.0, len(df))
    df['Response_Time_Hours'] = pd.to_numeric(df['Response_Time_Hours'], errors='coerce')
    df['Item_price'] = pd.to_numeric(df['Item_price'], errors='coerce')
    df['CSAT_Score'] = pd.to_numeric(df['CSAT_Score'], errors='coerce')
    df = df.dropna(subset=['CSAT_Score'])
    df['CSAT_Label'] = df['CSAT_Score'].apply(lambda x: 'Satisfied' if x >= 4 else 'Unsatisfied')
    return df

with st.spinner("Loading eCommerce data..."):
    df = load_data()

with st.sidebar:
    st.markdown("### 🛍️ DeepCSAT Analytics")
    st.markdown("---")
    page = st.radio("📊 Select Page", [
        "🏠 Overview",
        "📊 EDA Analysis",
        "🤖 CSAT Prediction",
        "👨‍💼 Agent Performance",
        "🏙️ City Analysis",
        "📋 Data Explorer"
    ])
    st.markdown("---")
    st.metric("📊 Total Records", f"{len(df):,}")
    satisfied = (df['CSAT_Score'] >= 4).sum()
    st.metric("😊 Satisfied", f"{satisfied:,}")
    st.metric("😞 Unsatisfied", f"{len(df)-satisfied:,}")

st.markdown("""
<div class="main-header">
    <h1 style="color:#F97316; margin:0; font-size:2rem;">🛍️ DeepCSAT - Ecommerce Analytics</h1>
    <p style="color:#94A3B8; margin:0.5rem 0 0 0;">Customer Satisfaction Prediction | ML-Powered Support Analytics</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("📊 Total Records", f"{len(df):,}")
with col2:
    st.metric("⭐ Avg CSAT", f"{df['CSAT_Score'].mean():.2f}")
with col3:
    sat_rate = (df['CSAT_Score'] >= 4).mean() * 100
    st.metric("😊 Satisfaction Rate", f"{sat_rate:.1f}%")
with col4:
    st.metric("⏱️ Avg Response Time", f"{df['Response_Time_Hours'].mean():.2f}h")
with col5:
    st.metric("👨‍💼 Agents", f"{df['Agent_name'].nunique():,}")

st.markdown("---")

if page == "🏠 Overview":
    st.markdown('<p class="section-title">📊 CSAT Overview</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        csat_dist = df['CSAT_Score'].value_counts().sort_index().reset_index()
        fig = px.bar(csat_dist, x='CSAT_Score', y='count',
            color='count', color_continuous_scale='Oranges',
            title='CSAT Score Distribution')
        fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
            font=dict(color='#94A3B8'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        label_dist = df['CSAT_Label'].value_counts().reset_index()
        fig2 = px.pie(label_dist, values='count', names='CSAT_Label',
            color_discrete_map={'Satisfied': '#22C55E', 'Unsatisfied': '#EF4444'},
            title='Satisfied vs Unsatisfied')
        fig2.update_layout(paper_bgcolor='#1A2333', font=dict(color='#94A3B8'))
        st.plotly_chart(fig2, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if 'category' in df.columns:
            cat_csat = df.groupby('category')['CSAT_Score'].mean().sort_values(ascending=False).reset_index()
            fig3 = px.bar(cat_csat, x='CSAT_Score', y='category',
                orientation='h', color='CSAT_Score',
                color_continuous_scale='Oranges',
                title='Avg CSAT by Category')
            fig3.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'), height=400,
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig3, use_container_width=True)

    with col2:
        if 'channel_name' in df.columns:
            channel_csat = df.groupby('channel_name')['CSAT_Score'].mean().reset_index()
            fig4 = px.bar(channel_csat, x='channel_name', y='CSAT_Score',
                color='CSAT_Score', color_continuous_scale='Oranges',
                title='Avg CSAT by Channel')
            fig4.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickangle=45),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig4, use_container_width=True)

elif page == "📊 EDA Analysis":
    st.markdown('<p class="section-title">🔬 Exploratory Data Analysis</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x='Response_Time_Hours', nbins=50,
            color='CSAT_Label',
            color_discrete_map={'Satisfied': '#22C55E', 'Unsatisfied': '#EF4444'},
            title='Response Time by CSAT',
            barmode='overlay', opacity=0.7)
        fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
            font=dict(color='#94A3B8'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', range=[0, 24]),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if 'Agent_Shift' in df.columns:
            shift_csat = df.groupby('Agent_Shift')['CSAT_Score'].mean().reset_index()
            fig2 = px.bar(shift_csat, x='Agent_Shift', y='CSAT_Score',
                color='CSAT_Score', color_continuous_scale='Oranges',
                title='Avg CSAT by Agent Shift')
            fig2.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig2, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if 'Tenure_Bucket' in df.columns:
            tenure_csat = df.groupby('Tenure_Bucket')['CSAT_Score'].mean().reset_index()
            fig3 = px.bar(tenure_csat, x='Tenure_Bucket', y='CSAT_Score',
                color='CSAT_Score', color_continuous_scale='Oranges',
                title='Avg CSAT by Agent Tenure')
            fig3.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickangle=45),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig3, use_container_width=True)

    with col2:
        if 'Product_category' in df.columns:
            prod_csat = df.groupby('Product_category')['CSAT_Score'].mean().sort_values(ascending=False).head(10).reset_index()
            fig4 = px.bar(prod_csat, x='CSAT_Score', y='Product_category',
                orientation='h', color='CSAT_Score',
                color_continuous_scale='Oranges',
                title='Top 10 Products by CSAT')
            fig4.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig4, use_container_width=True)

elif page == "🤖 CSAT Prediction":
    st.markdown('<p class="section-title">🤖 CSAT Prediction Model</p>', unsafe_allow_html=True)

    feature_cols = ['Response_Time_Hours', 'Item_price']
    cat_cols = []

    le_dict = {}
    ml_df = df.copy()

    for col in ['channel_name', 'category', 'Agent_Shift', 'Tenure_Bucket']:
        if col in ml_df.columns:
            le = LabelEncoder()
            ml_df[f'{col}_enc'] = le.fit_transform(ml_df[col].fillna('Unknown'))
            le_dict[col] = le
            feature_cols.append(f'{col}_enc')
            cat_cols.append(col)

    ml_df['CSAT_Binary'] = (ml_df['CSAT_Score'] >= 4).astype(int)
    ml_df = ml_df[feature_cols + ['CSAT_Binary']].dropna()

    X = ml_df[feature_cols]
    y = ml_df['CSAT_Binary']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_choice = st.selectbox("🤖 Select Model",
        ["Random Forest", "Gradient Boosting", "Logistic Regression"])

    with st.spinner(f"Training {model_choice}..."):
        if model_choice == "Random Forest":
            model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        elif model_choice == "Gradient Boosting":
            model = GradientBoostingClassifier(n_estimators=50, random_state=42)
        else:
            model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    from sklearn.metrics import precision_score, recall_score, f1_score
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("✅ Accuracy", f"{acc*100:.1f}%")
    with col2: st.metric("🎯 Precision", f"{prec*100:.1f}%")
    with col3: st.metric("📊 Recall", f"{rec*100:.1f}%")
    with col4: st.metric("⚡ F1 Score", f"{f1*100:.1f}%")

    col1, col2 = st.columns(2)
    with col1:
        cm = confusion_matrix(y_test, y_pred)
        fig = px.imshow(cm, text_auto=True,
            x=['Unsatisfied', 'Satisfied'],
            y=['Unsatisfied', 'Satisfied'],
            color_continuous_scale='Oranges',
            title='Confusion Matrix')
        fig.update_layout(paper_bgcolor='#1A2333', font=dict(color='#94A3B8'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if hasattr(model, 'feature_importances_'):
            feat_imp = pd.DataFrame({
                'Feature': feature_cols,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=True)
            fig2 = px.bar(feat_imp, x='Importance', y='Feature',
                orientation='h', color='Importance',
                color_continuous_scale='Oranges',
                title='Feature Importance')
            fig2.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
                font=dict(color='#94A3B8'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<p class="section-title">🎯 Predict CSAT</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        resp_time = st.slider("⏱️ Response Time (hours)", 0.0, 24.0, 2.0)
        item_price = st.number_input("💰 Item Price", 0.0, 10000.0, 500.0)
    with col2:
        input_vals = [resp_time, item_price]
        for col in cat_cols:
            if col in le_dict:
                val = st.selectbox(f"📦 {col}", le_dict[col].classes_)
                input_vals.append(le_dict[col].transform([val])[0])

    pred = model.predict([input_vals])[0]
    prob = model.predict_proba([input_vals])[0]

    if pred == 1:
        st.markdown(f"""
        <div style="background:#1A2333; border:2px solid #22C55E; border-radius:16px;
        padding:2rem; text-align:center; margin-top:1rem;">
            <h2 style="color:#22C55E; margin:0;">😊 SATISFIED Customer!</h2>
            <p style="color:#94A3B8;">Probability: <strong style="color:#22C55E">{prob[1]*100:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background:#1A2333; border:2px solid #EF4444; border-radius:16px;
        padding:2rem; text-align:center; margin-top:1rem;">
            <h2 style="color:#EF4444; margin:0;">😞 UNSATISFIED Customer!</h2>
            <p style="color:#94A3B8;">Probability: <strong style="color:#EF4444">{prob[0]*100:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)

elif page == "👨‍💼 Agent Performance":
    st.markdown('<p class="section-title">👨‍💼 Agent Performance</p>', unsafe_allow_html=True)

    agent_perf = df.groupby('Agent_name').agg({
        'CSAT_Score': 'mean',
        'Response_Time_Hours': 'mean',
        'Unique id': 'count'
    }).round(2).reset_index()
    agent_perf.columns = ['Agent', 'Avg CSAT', 'Avg Response Time', 'Total Cases']
    agent_perf = agent_perf.sort_values('Avg CSAT', ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(agent_perf.head(10), x='Avg CSAT', y='Agent',
            orientation='h', color='Avg CSAT', color_continuous_scale='Greens',
            title='Top 10 Agents by CSAT')
        fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
            font=dict(color='#94A3B8'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(agent_perf.tail(10), x='Avg CSAT', y='Agent',
            orientation='h', color='Avg CSAT', color_continuous_scale='Reds',
            title='Bottom 10 Agents by CSAT')
        fig2.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
            font=dict(color='#94A3B8'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.scatter(agent_perf, x='Avg Response Time', y='Avg CSAT',
        size='Total Cases', hover_name='Agent',
        color='Avg CSAT', color_continuous_scale='RdYlGn',
        title='Response Time vs CSAT by Agent')
    fig3.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
        font=dict(color='#94A3B8'),
        xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
    st.plotly_chart(fig3, use_container_width=True)

elif page == "🏙️ City Analysis":
    st.markdown('<p class="section-title">🏙️ City-wise Analysis</p>', unsafe_allow_html=True)

    if 'Customer_City' in df.columns:
        city_csat = df.groupby('Customer_City').agg({
            'CSAT_Score': 'mean',
            'Unique id': 'count'
        }).round(2).reset_index()
        city_csat.columns = ['City', 'Avg CSAT', 'Total Orders']
        city_csat = city_csat.sort_values('Total Orders', ascending=False).head(20)

        fig = px.bar(city_csat, x='City', y='Avg CSAT',
            color='Avg CSAT', color_continuous_scale='RdYlGn',
            title='Top 20 Cities by CSAT')
        fig.update_layout(paper_bgcolor='#1A2333', plot_bgcolor='#1A2333',
            font=dict(color='#94A3B8'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickangle=45),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'))
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(city_csat, use_container_width=True)

elif page == "📋 Data Explorer":
    st.markdown('<p class="section-title">📋 Data Explorer</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if 'category' in df.columns:
            cat_filter = st.selectbox("📦 Category",
                ['All'] + df['category'].dropna().unique().tolist())
        else:
            cat_filter = 'All'
    with col2:
        csat_filter = st.selectbox("⭐ CSAT",
            ['All', 'Satisfied (≥4)', 'Unsatisfied (<4)'])

    show_df = df.copy()
    if cat_filter != 'All' and 'category' in df.columns:
        show_df = show_df[show_df['category'] == cat_filter]
    if csat_filter == 'Satisfied (≥4)':
        show_df = show_df[show_df['CSAT_Score'] >= 4]
    elif csat_filter == 'Unsatisfied (<4)':
        show_df = show_df[show_df['CSAT_Score'] < 4]

    st.dataframe(show_df.head(500), use_container_width=True, height=400)
    csv = show_df.head(1000).to_csv(index=False)
    st.download_button("📥 Download Data", csv, "csat_data.csv", "text/csv")

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#94A3B8; font-size:0.8rem; padding:1rem;">
    🛍️ DeepCSAT Ecommerce | Built by <strong style="color:#F97316">Taiyba Shaikh</strong> | ML Project
</div>
""", unsafe_allow_html=True)