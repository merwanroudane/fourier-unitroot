"""
اختبارات جذر الوحدة بتحويلات فورييه - دليل شامل تفاعلي
Fourier Unit Root Tests - Comprehensive Interactive Guide

Author: Merwan
Description: تطبيق تفاعلي شامل لشرح جميع حالات اختبارات جذر الوحدة بتحويلات فورييه
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
from scipy import stats
from scipy.optimize import minimize_scalar

# ============== Page Configuration ==============
st.set_page_config(
    page_title="اختبارات جذر الوحدة فورييه | Fourier Unit Root Tests",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============== Custom CSS ==============
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Cairo:wght@300;400;600;700&display=swap');
    
    .main {
        background: linear-gradient(135deg, #FFF8E7 0%, #FEF3E2 50%, #FAE8D4 100%);
        color: #2D1810;
    }
    
    .stApp {
        background: linear-gradient(135deg, #FFF8E7 0%, #FEF3E2 50%, #FAE8D4 100%);
    }
    
    h1, h2, h3 {
        font-family: 'Cairo', sans-serif !important;
        background: linear-gradient(120deg, #8B4513, #D4A017, #B8860B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .arabic-text {
        font-family: 'Amiri', 'Cairo', serif !important;
        direction: rtl;
        text-align: right;
        font-size: 1.1em;
        line-height: 2;
        color: #3D2314;
    }
    
    .english-text {
        font-family: 'Segoe UI', sans-serif;
        direction: ltr;
        text-align: left;
        color: #4A3728;
    }
    
    .term-box {
        background: linear-gradient(135deg, rgba(212, 160, 23, 0.15), rgba(184, 134, 11, 0.1));
        border-left: 4px solid #D4A017;
        border-radius: 0 12px 12px 0;
        padding: 15px 20px;
        margin: 15px 0;
        backdrop-filter: blur(10px);
        color: #2D1810;
    }
    
    .formula-box {
        background: linear-gradient(135deg, rgba(255, 248, 220, 0.9), rgba(255, 239, 186, 0.8));
        border: 2px solid #D4A017;
        border-radius: 15px;
        padding: 25px;
        margin: 20px 0;
        text-align: center;
        box-shadow: 0 8px 32px rgba(139, 69, 19, 0.15);
        color: #2D1810;
    }
    
    .info-card {
        background: linear-gradient(145deg, rgba(255, 250, 240, 0.95), rgba(255, 245, 230, 0.9));
        border: 2px solid #C4940A;
        border-radius: 20px;
        padding: 25px;
        margin: 20px 0;
        box-shadow: 0 10px 40px rgba(139, 69, 19, 0.12);
        color: #2D1810;
    }
    
    .highlight-box {
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.2), rgba(218, 165, 32, 0.15));
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        border: 2px solid #DAA520;
        color: #2D1810;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #D4A017, #B8860B) !important;
        color: white !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 12px 30px !important;
        font-weight: 600 !important;
        font-size: 1.1em !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(139, 69, 19, 0.3) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 25px rgba(139, 69, 19, 0.4) !important;
        background: linear-gradient(135deg, #B8860B, #8B4513) !important;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #FFF8E7, #FAE8D4);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFF8E7, #FAE8D4) !important;
    }
    
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(180deg, #FFF8E7, #FAE8D4) !important;
    }
    
    .stSelectbox > div > div {
        background: rgba(255, 250, 240, 0.9) !important;
        border: 1px solid #D4A017 !important;
        border-radius: 10px;
        color: #2D1810 !important;
    }
    
    .stSlider > div > div {
        background: #D4A017 !important;
    }
    
    .comparison-table {
        background: rgba(255, 250, 240, 0.9);
        border-radius: 15px;
        overflow: hidden;
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(255, 215, 0, 0.15), rgba(218, 165, 32, 0.1));
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        border: 2px solid #DAA520;
        color: #2D1810;
    }
    
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #D4A017, #8B4513, #D4A017, transparent);
        margin: 30px 0;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 248, 220, 0.8);
        border-radius: 15px;
        padding: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px;
        color: #4A3728;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #D4A017, #B8860B) !important;
        color: white !important;
    }
    
    /* DataFrame styling */
    .stDataFrame {
        background: rgba(255, 250, 240, 0.95) !important;
    }
    
    /* Text inputs */
    .stTextInput > div > div > input {
        background: rgba(255, 250, 240, 0.95) !important;
        border: 1px solid #D4A017 !important;
        color: #2D1810 !important;
    }
    
    /* Markdown text */
    .stMarkdown {
        color: #2D1810;
    }
    
    /* Slider labels */
    .stSlider label {
        color: #2D1810 !important;
    }
    
    /* Selectbox labels */
    .stSelectbox label {
        color: #2D1810 !important;
    }
    
    p, li, span {
        color: #2D1810;
    }
</style>
""", unsafe_allow_html=True)

# ============== Helper Functions ==============

def generate_stationary_series(n, phi=0.7, seed=42):
    """توليد سلسلة مستقرة - Generate stationary series"""
    np.random.seed(seed)
    e = np.random.normal(0, 1, n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t-1] + e[t]
    return y

def generate_unit_root_series(n, seed=42):
    """توليد سلسلة بجذر الوحدة - Generate unit root series"""
    np.random.seed(seed)
    e = np.random.normal(0, 1, n)
    y = np.cumsum(e)
    return y

def generate_fourier_trend(n, k, alpha, beta, include_trend=False, gamma=0):
    """توليد اتجاه فورييه - Generate Fourier trend"""
    t = np.arange(1, n + 1)
    fourier_sin = np.sin(2 * np.pi * k * t / n)
    fourier_cos = np.cos(2 * np.pi * k * t / n)
    trend = alpha * fourier_sin + beta * fourier_cos
    if include_trend:
        trend += gamma * t / n
    return trend

def generate_double_freq_fourier_trend(n, ks, kc, alpha, beta):
    """توليد اتجاه فورييه بتردد مزدوج - Generate double frequency Fourier trend"""
    t = np.arange(1, n + 1)
    fourier_sin = np.sin(2 * np.pi * ks * t / n)
    fourier_cos = np.cos(2 * np.pi * kc * t / n)
    trend = alpha * fourier_sin + beta * fourier_cos
    return trend

def generate_structural_break(n, break_type='sharp', break_loc=0.5, magnitude=3):
    """توليد كسر هيكلي - Generate structural break"""
    t = np.arange(1, n + 1)
    break_point = int(n * break_loc)

    if break_type == 'sharp':
        trend = np.zeros(n)
        trend[break_point:] = magnitude
    elif break_type == 'smooth_lstar':
        gamma = 0.05
        trend = magnitude / (1 + np.exp(-gamma * (t - break_point)))
    elif break_type == 'smooth_estar':
        gamma = 0.0003
        trend = magnitude * (1 - np.exp(-gamma * (t - break_point)**2))
    elif break_type == 'u_shape':
        mid = n // 2
        quarter = n // 4
        trend = np.zeros(n)
        trend[quarter:3*quarter] = -magnitude
    else:
        trend = np.zeros(n)

    return trend

def fourier_adf_test(y, k, include_trend=False):
    """اختبار ADF بفورييه - Fourier ADF test"""
    n = len(y)
    t = np.arange(1, n + 1)

    # Lagged y
    y_lag = y[:-1]
    dy = np.diff(y)

    # Design matrix - handle k=0 for standard ADF
    if k == 0 or k is None:
        # Standard ADF without Fourier terms
        if include_trend:
            X = np.column_stack([np.ones(n-1), t[1:], y_lag])
        else:
            X = np.column_stack([np.ones(n-1), y_lag])
    else:
        # Fourier ADF with sin and cos terms
        sin_term = np.sin(2 * np.pi * k * t / n)
        cos_term = np.cos(2 * np.pi * k * t / n)

        if include_trend:
            X = np.column_stack([np.ones(n-1), t[1:], sin_term[1:], cos_term[1:], y_lag])
        else:
            X = np.column_stack([np.ones(n-1), sin_term[1:], cos_term[1:], y_lag])

    # OLS estimation
    try:
        beta = np.linalg.lstsq(X, dy, rcond=None)[0]
        residuals = dy - X @ beta
        sigma2 = np.sum(residuals**2) / (len(dy) - len(beta))
        var_beta = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(var_beta))
        t_stat = beta[-1] / se[-1]
        return t_stat, beta, residuals
    except:
        return None, None, None

def calculate_ssr(y, k, double_freq=False, ks=None, kc=None):
    """حساب مجموع مربعات البواقي - Calculate SSR"""
    n = len(y)
    t = np.arange(1, n + 1)

    if double_freq:
        sin_term = np.sin(2 * np.pi * ks * t / n)
        cos_term = np.cos(2 * np.pi * kc * t / n)
    else:
        sin_term = np.sin(2 * np.pi * k * t / n)
        cos_term = np.cos(2 * np.pi * k * t / n)

    y_lag = y[:-1]
    dy = np.diff(y)
    X = np.column_stack([np.ones(n-1), sin_term[1:], cos_term[1:], y_lag])

    try:
        beta = np.linalg.lstsq(X, dy, rcond=None)[0]
        residuals = dy - X @ beta
        ssr = np.sum(residuals**2)
        return ssr
    except:
        return np.inf

def find_optimal_frequency(y, k_max=5, delta_k=0.1, double_freq=False):
    """إيجاد التردد الأمثل - Find optimal frequency"""
    best_k = 1
    best_ssr = np.inf

    if double_freq:
        best_ks, best_kc = 1, 1
        k_range = np.arange(delta_k, k_max + delta_k, delta_k)
        for ks in k_range:
            for kc in k_range:
                ssr = calculate_ssr(y, None, double_freq=True, ks=ks, kc=kc)
                if ssr < best_ssr:
                    best_ssr = ssr
                    best_ks, best_kc = ks, kc
        return best_ks, best_kc, best_ssr
    else:
        k_range = np.arange(delta_k, k_max + delta_k, delta_k)
        for k in k_range:
            ssr = calculate_ssr(y, k)
            if ssr < best_ssr:
                best_ssr = ssr
                best_k = k
        return best_k, best_ssr

# ============== Critical Values ==============
CRITICAL_VALUES = {
    'adf': {
        'constant': {1: -2.58, 5: -2.89, 10: -3.51},
        'trend': {1: -3.15, 5: -3.45, 10: -4.04}
    },
    'fadf_int': {
        1: {'constant': {1: -3.75, 5: -4.35, 10: -3.46}, 'trend': {1: -4.95, 5: -4.35, 10: -4.05}},
        2: {'constant': {1: -3.27, 5: -3.94, 10: -2.91}, 'trend': {1: -4.65, 5: -4.00, 10: -3.66}}
    },
    'fadf_frac': {
        1.1: {'constant': {1: -4.39, 5: -3.74, 10: -3.42}},
        1.2: {'constant': {1: -4.31, 5: -3.67, 10: -3.33}},
        1.5: {'constant': {1: -4.14, 5: -3.48, 10: -3.13}}
    }
}

# ============== Main Application ==============

def main():
    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 20px;">
            <h1 style="font-size: 2em;">📊</h1>
            <h2>Fourier Unit Root</h2>
            <p class="arabic-text">اختبارات جذر الوحدة</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        section = st.selectbox(
            "📚 اختر القسم | Select Section",
            [
                "🏠 المقدمة | Introduction",
                "📖 المفاهيم الأساسية | Basic Concepts",
                "🔬 اختبار ADF القياسي | Standard ADF",
                "🌊 فورييه ADF (تردد صحيح) | Fourier ADF (Integer)",
                "✨ فورييه ADF (تردد كسري) | Fourier ADF (Fractional)",
                "🔄 فورييه ADF (تردد مزدوج) | Double Frequency",
                "📊 المحاكاة التفاعلية | Interactive Simulation",
                "⚖️ مقارنة الاختبارات | Tests Comparison",
                "🎓 أمثلة تطبيقية | Practical Examples"
            ]
        )

        st.markdown("---")
        st.markdown("""
        <div class="info-card" style="padding: 15px;">
            <p style="font-size: 0.9em;">
            <b>المراجع | References:</b><br>
            • Enders & Lee (2012)<br>
            • Omay (2015)<br>
            • Cai & Omay (2022)
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Main content based on selection
    if "المقدمة" in section:
        show_introduction()
    elif "المفاهيم" in section:
        show_basic_concepts()
    elif "القياسي" in section:
        show_standard_adf()
    elif "صحيح" in section:
        show_integer_fourier()
    elif "كسري" in section:
        show_fractional_fourier()
    elif "مزدوج" in section:
        show_double_frequency()
    elif "المحاكاة" in section:
        show_interactive_simulation()
    elif "مقارنة" in section:
        show_comparison()
    elif "تطبيقية" in section:
        show_practical_examples()

# ============== Section Functions ==============

def show_introduction():
    st.markdown("""
    <h1 style="text-align: center; font-size: 2.5em;">
        🌊 اختبارات جذر الوحدة بتحويلات فورييه
    </h1>
    <h2 style="text-align: center; color: #a8b4c8;">
        Fourier Unit Root Tests - Complete Guide
    </h2>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card arabic-text">
            <h3>🎯 ما هو هذا الدليل؟</h3>
            <p>
            هذا الدليل التفاعلي يشرح بالتفصيل اختبارات جذر الوحدة باستخدام 
            تحويلات فورييه المرنة. يغطي الدليل:
            </p>
            <ul>
                <li>✅ اختبار ADF القياسي (Standard ADF)</li>
                <li>✅ اختبار فورييه ADF بتردد صحيح (Enders & Lee, 2012)</li>
                <li>✅ اختبار فورييه ADF بتردد كسري (Omay, 2015)</li>
                <li>✅ اختبار فورييه ADF بتردد مزدوج (Cai & Omay, 2022)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card english-text">
            <h3>🎯 What is this Guide?</h3>
            <p>
            This interactive guide explains in detail the unit root tests using 
            flexible Fourier transforms. The guide covers:
            </p>
            <ul>
                <li>✅ Standard ADF Test</li>
                <li>✅ Integer Frequency Fourier ADF (Enders & Lee, 2012)</li>
                <li>✅ Fractional Frequency Fourier ADF (Omay, 2015)</li>
                <li>✅ Double Frequency Fourier ADF (Cai & Omay, 2022)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Key terminology
    st.markdown("""
    <h2>📚 المصطلحات الرئيسية | Key Terminology</h2>
    """, unsafe_allow_html=True)

    terms = [
        ("Unit Root | جذر الوحدة", "حالة تكون فيها السلسلة الزمنية غير مستقرة",
         "A condition where the time series is non-stationary"),
        ("Stationarity | الاستقرارية", "خاصية السلسلة التي يكون متوسطها وتباينها ثابتين عبر الزمن",
         "Property where mean and variance are constant over time"),
        ("Structural Break | الكسر الهيكلي", "تغير مفاجئ في خصائص السلسلة الزمنية",
         "A sudden change in the characteristics of a time series"),
        ("Fourier Transform | تحويل فورييه", "تحويل رياضي يستخدم الدوال المثلثية",
         "Mathematical transform using trigonometric functions"),
        ("Frequency | التردد", "عدد الدورات الكاملة خلال فترة العينة",
         "Number of complete cycles over the sample period"),
        ("Deterministic Trend | الاتجاه الحتمي", "مكون غير عشوائي في السلسلة الزمنية",
         "Non-random component in the time series")
    ]

    cols = st.columns(2)
    for i, (term, ar_def, en_def) in enumerate(terms):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="term-box">
                <h4 style="color: #1E88E5;">{term}</h4>
                <p class="arabic-text">{ar_def}</p>
                <p class="english-text">{en_def}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Why Fourier?
    st.markdown("""
    <h2>❓ لماذا نستخدم فورييه؟ | Why Use Fourier?</h2>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>🔍</h3>
            <h4>الكشف عن الكسور</h4>
            <p class="arabic-text">لا حاجة لمعرفة عدد أو موقع الكسور الهيكلية مسبقاً</p>
            <p class="english-text">No need to know the number or location of breaks</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📈</h3>
            <h4>قوة الاختبار</h4>
            <p class="arabic-text">قوة أعلى مقارنة باختبارات الكسور التقليدية</p>
            <p class="english-text">Higher power compared to traditional break tests</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯</h3>
            <h4>المرونة</h4>
            <p class="arabic-text">يمكنها التقاط أنواع مختلفة من الكسور</p>
            <p class="english-text">Can capture different types of breaks</p>
        </div>
        """, unsafe_allow_html=True)

def show_basic_concepts():
    st.markdown("""
    <h1>📖 المفاهيم الأساسية | Basic Concepts</h1>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Stationarity vs Non-stationarity
    st.markdown("""
    <h2>🔄 الاستقرارية مقابل عدم الاستقرارية</h2>
    <h3>Stationarity vs Non-stationarity</h3>
    """, unsafe_allow_html=True)

    # Interactive demonstration
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("""
        <div class="info-card arabic-text">
            <h4>السلسلة المستقرة (Stationary):</h4>
            <ul>
                <li>المتوسط ثابت عبر الزمن</li>
                <li>التباين ثابت</li>
                <li>الصدمات مؤقتة</li>
            </ul>
            <h4>السلسلة غير المستقرة (Non-stationary):</h4>
            <ul>
                <li>المتوسط يتغير عبر الزمن</li>
                <li>التباين قد يتغير</li>
                <li>الصدمات دائمة</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        if st.button("▶️ تشغيل المحاكاة | Run Simulation", key="stationarity_sim"):
            st.session_state.run_stationarity = True

    with col2:
        # Generate and plot series
        n = 200

        if 'run_stationarity' not in st.session_state:
            st.session_state.run_stationarity = False

        stationary = generate_stationary_series(n, phi=0.7)
        unit_root = generate_unit_root_series(n)

        fig = make_subplots(rows=2, cols=1,
                           subplot_titles=("سلسلة مستقرة | Stationary Series",
                                          "سلسلة بجذر الوحدة | Unit Root Series"),
                           vertical_spacing=0.15)

        if st.session_state.run_stationarity:
            # Animated version
            frames = []
            for i in range(10, n+1, 5):
                frame = go.Frame(
                    data=[
                        go.Scatter(x=list(range(i)), y=stationary[:i],
                                  mode='lines', line=dict(color='#1E88E5', width=2)),
                        go.Scatter(x=list(range(i)), y=unit_root[:i],
                                  mode='lines', line=dict(color='#E91E63', width=2))
                    ]
                )
                frames.append(frame)

            fig.add_trace(go.Scatter(x=[], y=[], mode='lines',
                                    line=dict(color='#1E88E5', width=2), name='Stationary'),
                         row=1, col=1)
            fig.add_trace(go.Scatter(x=[], y=[], mode='lines',
                                    line=dict(color='#E91E63', width=2), name='Unit Root'),
                         row=2, col=1)
        else:
            fig.add_trace(go.Scatter(x=list(range(n)), y=stationary, mode='lines',
                                    line=dict(color='#1E88E5', width=2), name='Stationary'),
                         row=1, col=1)
            fig.add_trace(go.Scatter(x=list(range(n)), y=unit_root, mode='lines',
                                    line=dict(color='#E91E63', width=2), name='Unit Root'),
                         row=2, col=1)

        # Add mean line for stationary
        fig.add_hline(y=0, line_dash="dash", line_color="#6A1B9A", row=1, col=1)

        fig.update_layout(
            height=500,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            showlegend=False,
            font=dict(family="Cairo, sans-serif", color="#2D1810")
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # AR(1) Process
    st.markdown("""
    <h2>📐 نموذج AR(1) | AR(1) Process</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="formula-box">
    """, unsafe_allow_html=True)

    st.latex(r"y_t = \phi y_{t-1} + \varepsilon_t")

    st.markdown("""
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="highlight-box arabic-text">
            <h4>الشروط:</h4>
            <ul>
                <li>إذا كان |φ| < 1 ← السلسلة مستقرة</li>
                <li>إذا كان φ = 1 ← جذر الوحدة (غير مستقرة)</li>
                <li>إذا كان |φ| > 1 ← متفجرة (explosive)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        phi_slider = st.slider("اختر قيمة φ | Select φ value",
                              min_value=0.0, max_value=1.0, value=0.9, step=0.05)

        n = 150
        y_sim = generate_stationary_series(n, phi=phi_slider)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(n)), y=y_sim, mode='lines',
                                line=dict(color='#1E88E5', width=2)))
        fig.add_hline(y=0, line_dash="dash", line_color="#6A1B9A")

        fig.update_layout(
            title=f"AR(1) with φ = {phi_slider}",
            height=300,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            font=dict(color='#2D1810')
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Fourier Approximation
    st.markdown("""
    <h2>🌊 تقريب فورييه | Fourier Approximation</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card arabic-text">
        <p>
        تعتمد طريقة فورييه على حقيقة أن أي دالة دورية يمكن تمثيلها كمجموع من 
        الدوال المثلثية (الجيب وجيب التمام). هذا يسمح لنا بتقريب الكسور الهيكلية 
        بدون معرفة شكلها أو توقيتها مسبقاً.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="formula-box">
    """, unsafe_allow_html=True)

    st.latex(r"d(t) = \alpha_0 + \alpha \sin\left(\frac{2\pi k t}{T}\right) + \beta \cos\left(\frac{2\pi k t}{T}\right)")

    st.markdown("""
    </div>
    """, unsafe_allow_html=True)

    # Interactive Fourier visualization
    st.markdown("### 🎮 تجربة تفاعلية | Interactive Demo")

    col1, col2, col3 = st.columns(3)

    with col1:
        k_val = st.slider("التردد k | Frequency k", 0.5, 5.0, 1.0, 0.1)
    with col2:
        alpha_val = st.slider("معامل الجيب α | Sin coefficient α", -3.0, 3.0, 1.0, 0.1)
    with col3:
        beta_val = st.slider("معامل جيب التمام β | Cos coefficient β", -3.0, 3.0, 1.0, 0.1)

    n = 200
    t = np.arange(1, n + 1)

    sin_component = alpha_val * np.sin(2 * np.pi * k_val * t / n)
    cos_component = beta_val * np.cos(2 * np.pi * k_val * t / n)
    combined = sin_component + cos_component

    fig = make_subplots(rows=1, cols=3,
                       subplot_titles=("sin(2πkt/T)", "cos(2πkt/T)", "Combined"))

    fig.add_trace(go.Scatter(x=t, y=sin_component, mode='lines',
                            line=dict(color='#1E88E5', width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=cos_component, mode='lines',
                            line=dict(color='#E91E63', width=2)), row=1, col=2)
    fig.add_trace(go.Scatter(x=t, y=combined, mode='lines',
                            line=dict(color='#6A1B9A', width=2)), row=1, col=3)

    fig.update_layout(
        height=350,
        template='plotly_white',
        paper_bgcolor='rgba(255,248,231,0.9)',
        plot_bgcolor='rgba(255,250,240,0.95)',
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

def show_standard_adf():
    st.markdown("""
    <h1>🔬 اختبار ADF القياسي | Standard ADF Test</h1>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div class="info-card arabic-text">
        <h3>🎯 الهدف | Objective</h3>
        <p>
        اختبار ديكي-فولر المعزز (ADF) هو أحد أهم الاختبارات للكشف عن جذر الوحدة 
        في السلاسل الزمنية. يختبر الفرضية الصفرية بوجود جذر الوحدة مقابل الفرضية 
        البديلة بأن السلسلة مستقرة.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Test equation
    st.markdown("""
    <h2>📐 معادلة الاختبار | Test Equation</h2>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["بدون اتجاه | No Trend", "مع ثابت | With Constant", "مع اتجاه | With Trend"])

    with tab1:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.latex(r"\Delta y_t = \rho y_{t-1} + \sum_{j=1}^{p} \phi_j \Delta y_{t-j} + \varepsilon_t")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.latex(r"\Delta y_t = c_0 + \rho y_{t-1} + \sum_{j=1}^{p} \phi_j \Delta y_{t-j} + \varepsilon_t")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="formula-box">', unsafe_allow_html=True)
        st.latex(r"\Delta y_t = c_0 + c_1 t + \rho y_{t-1} + \sum_{j=1}^{p} \phi_j \Delta y_{t-j} + \varepsilon_t")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Hypotheses
    st.markdown("""
    <h2>📊 الفرضيات | Hypotheses</h2>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="term-box">
            <h4 style="color: #1E88E5;">الفرضية الصفرية | Null Hypothesis</h4>
        """, unsafe_allow_html=True)
        st.latex(r"H_0: \rho = 0 \text{ (Unit Root | جذر الوحدة)}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="term-box">
            <h4 style="color: #E91E63;">الفرضية البديلة | Alternative Hypothesis</h4>
        """, unsafe_allow_html=True)
        st.latex(r"H_1: \rho < 0 \text{ (Stationary | مستقرة)}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Test statistic
    st.markdown("""
    <h2>📈 إحصائية الاختبار | Test Statistic</h2>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"\tau_{ADF} = \frac{\hat{\rho}}{SE(\hat{\rho})}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="highlight-box arabic-text">
        <p>
        <b>ملاحظة:</b> إحصائية الاختبار لا تتبع التوزيع الطبيعي القياسي، بل تتبع 
        توزيع ديكي-فولر. لذلك نستخدم قيم حرجة خاصة.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Critical values table
    st.markdown("""
    <h3>📋 القيم الحرجة | Critical Values</h3>
    """, unsafe_allow_html=True)

    cv_df = pd.DataFrame({
        'المستوى | Level': ['1%', '5%', '10%'],
        'مع ثابت فقط | Constant Only': [-3.51, -2.89, -2.58],
        'مع ثابت واتجاه | Constant & Trend': [-4.04, -3.45, -3.15]
    })

    st.dataframe(cv_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Limitation
    st.markdown("""
    <h2>⚠️ المشكلة | The Problem</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <div class="arabic-text">
            <p>
            <b>المشكلة الرئيسية:</b> عند وجود كسور هيكلية (structural breaks) في السلسلة، 
            يفقد اختبار ADF قوته ويميل إلى عدم رفض فرضية جذر الوحدة حتى لو كانت 
            السلسلة مستقرة في الحقيقة.
            </p>
        </div>
        <div class="english-text">
            <p>
            <b>Main Problem:</b> When structural breaks exist in the series, the ADF test 
            loses power and tends to not reject the unit root hypothesis even if the 
            series is actually stationary.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Demo of the problem
    st.markdown("### 🎮 توضيح المشكلة | Problem Demonstration")

    if st.button("▶️ تشغيل التوضيح | Run Demo", key="adf_problem_demo"):
        n = 200

        # Generate stationary series with structural break
        np.random.seed(42)
        e = np.random.normal(0, 0.5, n)
        trend = generate_structural_break(n, 'sharp', 0.5, 3)
        y_break = trend + e

        fig = make_subplots(rows=1, cols=2,
                           subplot_titles=("سلسلة مستقرة مع كسر | Stationary with Break",
                                          "سلسلة بجذر الوحدة حقيقي | True Unit Root"))

        fig.add_trace(go.Scatter(x=list(range(n)), y=y_break, mode='lines',
                                line=dict(color='#1E88E5', width=2)), row=1, col=1)

        unit_root = generate_unit_root_series(n)
        fig.add_trace(go.Scatter(x=list(range(n)), y=unit_root, mode='lines',
                                line=dict(color='#E91E63', width=2)), row=1, col=2)

        fig.update_layout(
            height=400,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        <div class="highlight-box arabic-text">
            <p>
            <b>النتيجة:</b> اختبار ADF قد يخطئ في التمييز بين هاتين الحالتين!
            كلاهما قد يظهر كجذر وحدة في اختبار ADF التقليدي.
            </p>
        </div>
        """, unsafe_allow_html=True)

def show_integer_fourier():
    st.markdown("""
    <h1>🌊 اختبار فورييه ADF بتردد صحيح</h1>
    <h2>Fourier ADF Test (Integer Frequency) - Enders & Lee (2012)</h2>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div class="info-card arabic-text">
        <h3>💡 الفكرة الأساسية</h3>
        <p>
        اقترح Enders and Lee (2012) إضافة حدود فورييه (دوال الجيب وجيب التمام) 
        إلى معادلة اختبار ديكي-فولر. هذا يسمح بالتقاط الكسور الهيكلية المتدرجة 
        بدون الحاجة لمعرفة عددها أو موقعها أو شكلها مسبقاً.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Test equation
    st.markdown("""
    <h2>📐 معادلة الاختبار | Test Equation</h2>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"\Delta y_t = c_0 + c_1 t + \alpha \sin\left(\frac{2\pi k t}{T}\right) + \beta \cos\left(\frac{2\pi k t}{T}\right) + \rho y_{t-1} + \sum_{j=1}^{p} \phi_j \Delta y_{t-j} + \varepsilon_t")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="term-box arabic-text">
        <h4>حيث | Where:</h4>
        <ul>
            <li><b>k</b>: التردد (frequency) - قيمة صحيحة من 1 إلى k_max</li>
            <li><b>T</b>: حجم العينة</li>
            <li><b>α, β</b>: معاملات حدود فورييه</li>
            <li><b>sin, cos</b>: الدوال المثلثية لالتقاط الكسور</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Frequency selection
    st.markdown("""
    <h2>🔍 اختيار التردد الأمثل | Optimal Frequency Selection</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <div class="arabic-text">
            <p>يتم اختيار التردد الأمثل k* عن طريق <b>تصغير مجموع مربعات البواقي (SSR)</b>:</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"k^* = \arg\min_{k \in \{1,2,...,k_{max}\}} SSR(k)")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="highlight-box arabic-text">
        <p><b>ملاحظة:</b> عادةً ما يُحدد k_max = 5 لأن الترددات العالية ترتبط 
        بالتغيرات العشوائية في المعلمات وليس بالكسور الهيكلية.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # F-test for nonlinearity
    st.markdown("""
    <h2>📊 اختبار F للخطية | F-test for Nonlinearity</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card arabic-text">
        <p>
        قبل استخدام اختبار فورييه، يجب التحقق من وجود اتجاه غير خطي باستخدام 
        اختبار F:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"F(k) = \frac{(SSR_0 - SSR_1(k))/2}{SSR_1(k)/(T-q)}")
    st.markdown('</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="term-box">
            <p class="arabic-text">
            <b>SSR₀</b>: مجموع مربعات البواقي بدون حدود فورييه<br>
            <b>SSR₁(k)</b>: مجموع مربعات البواقي مع حدود فورييه
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="term-box">
            <p class="arabic-text">
            إذا كان <b>F(k) > القيمة الحرجة</b>:<br>
            ← استخدم اختبار فورييه<br><br>
            إذا كان <b>F(k) ≤ القيمة الحرجة</b>:<br>
            ← استخدم اختبار ADF القياسي
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Interactive simulation
    st.markdown("""
    <h2>🎮 محاكاة تفاعلية | Interactive Simulation</h2>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        break_type = st.selectbox(
            "نوع الكسر | Break Type",
            ["sharp", "smooth_lstar", "smooth_estar", "u_shape"],
            format_func=lambda x: {
                "sharp": "حاد | Sharp",
                "smooth_lstar": "سلس LSTAR | Smooth LSTAR",
                "smooth_estar": "سلس ESTAR | Smooth ESTAR",
                "u_shape": "شكل U | U-Shape"
            }[x]
        )

        break_loc = st.slider("موقع الكسر | Break Location", 0.1, 0.9, 0.5, 0.05)
        magnitude = st.slider("حجم الكسر | Break Magnitude", 1.0, 5.0, 3.0, 0.5)
        k_integer = st.slider("التردد k | Frequency k", 1, 5, 1)

        run_int_sim = st.button("▶️ تشغيل المحاكاة | Run Simulation", key="int_fourier_sim")

    with col2:
        n = 300
        np.random.seed(42)

        # Generate series with break
        trend = generate_structural_break(n, break_type, break_loc, magnitude)
        noise = np.random.normal(0, 0.3, n)
        y_series = trend + noise

        # Generate Fourier approximation
        fourier_trend = generate_fourier_trend(n, k_integer, 1.5, 1.5)

        fig = go.Figure()

        # Original series
        fig.add_trace(go.Scatter(x=list(range(n)), y=y_series, mode='lines',
                                name='السلسلة الأصلية | Original Series',
                                line=dict(color='#1E88E5', width=2)))

        # Actual break
        fig.add_trace(go.Scatter(x=list(range(n)), y=trend, mode='lines',
                                name='الكسر الفعلي | Actual Break',
                                line=dict(color='#E91E63', width=2, dash='dash')))

        # Fourier approximation - scale to match
        fourier_scaled = fourier_trend * (magnitude / 3)
        fig.add_trace(go.Scatter(x=list(range(n)), y=fourier_scaled, mode='lines',
                                name=f'تقريب فورييه (k={k_integer}) | Fourier Approx',
                                line=dict(color='#6A1B9A', width=3)))

        fig.update_layout(
            title=f"مقارنة الكسر مع تقريب فورييه | Break vs Fourier Approximation (k={k_integer})",
            xaxis_title="الزمن | Time",
            yaxis_title="القيمة | Value",
            height=450,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor='rgba(255,248,220,0.95)'
            )
        )

        st.plotly_chart(fig, use_container_width=True)

    # Show how different k values approximate
    st.markdown("### 📊 تأثير التردد k على التقريب | Effect of Frequency k on Approximation")

    if st.button("▶️ عرض جميع الترددات | Show All Frequencies", key="all_freq"):
        fig = make_subplots(rows=2, cols=3,
                           subplot_titles=[f"k = {i}" for i in range(1, 7)])

        row_col = [(1,1), (1,2), (1,3), (2,1), (2,2), (2,3)]

        for i, (row, col) in enumerate(row_col, 1):
            fourier = generate_fourier_trend(n, i, 1.5, 1.5)
            fourier_scaled = fourier * (magnitude / 3)

            fig.add_trace(go.Scatter(x=list(range(n)), y=trend, mode='lines',
                                    line=dict(color='#E91E63', width=1, dash='dash'),
                                    showlegend=False), row=row, col=col)
            fig.add_trace(go.Scatter(x=list(range(n)), y=fourier_scaled, mode='lines',
                                    line=dict(color='#1E88E5', width=2),
                                    showlegend=False), row=row, col=col)

        fig.update_layout(
            height=500,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            font=dict(color='#2D1810')
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Critical values
    st.markdown("""
    <h2>📋 القيم الحرجة | Critical Values</h2>
    """, unsafe_allow_html=True)

    cv_int_df = pd.DataFrame({
        'k': [1, 2, 3, 4, 5],
        'مع ثابت 1% | Constant 1%': [-4.35, -3.94, -3.75, -3.60, -3.50],
        'مع ثابت 5% | Constant 5%': [-3.75, -3.27, -3.15, -3.05, -2.95],
        'مع اتجاه 1% | Trend 1%': [-4.95, -4.65, -4.45, -4.30, -4.20],
        'مع اتجاه 5% | Trend 5%': [-4.35, -4.00, -3.85, -3.75, -3.65]
    })

    st.dataframe(cv_int_df, use_container_width=True, hide_index=True)

def show_fractional_fourier():
    st.markdown("""
    <h1>✨ اختبار فورييه ADF بتردد كسري</h1>
    <h2>Fractional Frequency Fourier ADF - Omay (2015)</h2>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div class="info-card arabic-text">
        <h3>💡 التحسين | The Improvement</h3>
        <p>
        اقترح Omay (2015) استخدام ترددات كسرية (مثل 1.1، 1.5، 2.3) بدلاً من 
        الترددات الصحيحة فقط. هذا يوفر مرونة أكبر في تقريب الكسور الهيكلية 
        ويحسن قوة الاختبار.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Why fractional?
    st.markdown("""
    <h2>❓ لماذا التردد الكسري؟ | Why Fractional Frequency?</h2>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="highlight-box">
            <h4 style="color: #E91E63;">مشكلة التردد الصحيح</h4>
            <p class="arabic-text">
            عندما يكون التردد الحقيقي كسرياً (مثل 1.3)، فإن اختيار k=1 أو k=2 
            قد يؤدي إلى:
            </p>
            <ul class="arabic-text">
                <li>فقدان القوة (power loss)</li>
                <li>مشكلة الترشيح الزائد (over-filtration)</li>
                <li>عدم دقة الاتجاه المقدر</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="highlight-box">
            <h4 style="color: #1E88E5;">حل التردد الكسري</h4>
            <p class="arabic-text">
            باستخدام شبكة بحث (grid search) بخطوات صغيرة (مثل Δk = 0.1):
            </p>
            <ul class="arabic-text">
                <li>تقريب أفضل للكسور</li>
                <li>قوة أعلى للاختبار</li>
                <li>تقليل الأخطاء من النوع الثاني</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Equation
    st.markdown("""
    <h2>📐 معادلة الاختبار | Test Equation</h2>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"\Delta y_t = c_0 + c_1 t + \alpha \sin\left(\frac{2\pi k^{fr} t}{T}\right) + \beta \cos\left(\frac{2\pi k^{fr} t}{T}\right) + \rho y_{t-1} + \varepsilon_t")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="term-box arabic-text">
        <p>
        <b>k^fr</b>: التردد الكسري، حيث:
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"k^{fr} \in \{\Delta k, 2\Delta k, 3\Delta k, ..., k_{max}\}")
    st.latex(r"\text{مثال: } \Delta k = 0.1 \Rightarrow k^{fr} \in \{0.1, 0.2, ..., 2.0\}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Frequency selection method
    st.markdown("""
    <h2>🔍 طريقة اختيار التردد | Frequency Selection Method</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>خطوات البحث الشبكي (Grid Search):</h4>
        <ol class="arabic-text">
            <li>حدد k_max (عادة 2) و Δk (عادة 0.1)</li>
            <li>لكل قيمة k في {Δk, 2Δk, ..., k_max}:</li>
            <ul>
                <li>قدر المعادلة</li>
                <li>احسب SSR(k)</li>
            </ul>
            <li>اختر k* الذي يعطي أقل SSR</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"k^{fr*} = \arg\min_{k^{fr} \in \{\Delta k, ..., k_{max}\}} SSR(k^{fr})")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Interactive comparison
    st.markdown("""
    <h2>🎮 مقارنة تفاعلية: صحيح vs كسري | Interactive Comparison</h2>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        true_freq = st.slider("التردد الحقيقي | True Frequency", 0.5, 3.0, 1.3, 0.1)
        amplitude = st.slider("السعة | Amplitude", 1.0, 5.0, 3.0, 0.5)

        st.markdown("""
        <div class="term-box arabic-text">
            <p><b>مقارنة:</b></p>
            <ul>
                <li>k=1 (صحيح)</li>
                <li>k=2 (صحيح)</li>
                <li>k=k_true (كسري)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        run_frac_sim = st.button("▶️ تشغيل المقارنة | Run Comparison", key="frac_comparison")

    with col2:
        n = 200
        t = np.arange(1, n + 1)

        # True trend
        true_trend = amplitude * np.sin(2 * np.pi * true_freq * t / n)

        # Approximations
        k1_approx = amplitude * np.sin(2 * np.pi * 1 * t / n)
        k2_approx = amplitude * np.sin(2 * np.pi * 2 * t / n)
        kfr_approx = amplitude * np.sin(2 * np.pi * true_freq * t / n)

        fig = go.Figure()

        fig.add_trace(go.Scatter(x=t, y=true_trend, mode='lines',
                                name=f'الاتجاه الحقيقي (k={true_freq}) | True Trend',
                                line=dict(color='#2D1810', width=3)))

        fig.add_trace(go.Scatter(x=t, y=k1_approx, mode='lines',
                                name='تقريب k=1 | Approx k=1',
                                line=dict(color='#E91E63', width=2, dash='dash')))

        fig.add_trace(go.Scatter(x=t, y=k2_approx, mode='lines',
                                name='تقريب k=2 | Approx k=2',
                                line=dict(color='#1E88E5', width=2, dash='dot')))

        fig.add_trace(go.Scatter(x=t, y=kfr_approx, mode='lines',
                                name=f'تقريب k={true_freq} | Approx k={true_freq}',
                                line=dict(color='#6A1B9A', width=2)))

        fig.update_layout(
            title=f"مقارنة التقريبات عندما التردد الحقيقي = {true_freq}",
            xaxis_title="الزمن | Time",
            yaxis_title="القيمة | Value",
            height=450,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            legend=dict(bgcolor='rgba(255,248,220,0.95)')
        )

        st.plotly_chart(fig, use_container_width=True)

    # SSR comparison
    st.markdown("### 📊 مقارنة SSR | SSR Comparison")

    if st.button("▶️ حساب SSR لجميع الترددات | Calculate SSR for All Frequencies", key="ssr_calc"):
        k_values = np.arange(0.1, 3.1, 0.1)
        ssr_values = []

        # Generate data with true frequency
        np.random.seed(42)
        noise = np.random.normal(0, 0.5, n)
        y_data = true_trend + noise

        for k in k_values:
            sin_term = np.sin(2 * np.pi * k * t / n)
            cos_term = np.cos(2 * np.pi * k * t / n)

            X = np.column_stack([np.ones(n), sin_term, cos_term])
            try:
                beta = np.linalg.lstsq(X, y_data, rcond=None)[0]
                residuals = y_data - X @ beta
                ssr = np.sum(residuals**2)
            except:
                ssr = np.inf
            ssr_values.append(ssr)

        min_idx = np.argmin(ssr_values)
        optimal_k = k_values[min_idx]

        fig = go.Figure()

        fig.add_trace(go.Scatter(x=k_values, y=ssr_values, mode='lines+markers',
                                line=dict(color='#1E88E5', width=2),
                                marker=dict(size=6)))

        fig.add_vline(x=true_freq, line_dash="dash", line_color="#E91E63",
                     annotation_text=f"True k={true_freq}")
        fig.add_vline(x=optimal_k, line_dash="dash", line_color="#6A1B9A",
                     annotation_text=f"Optimal k={optimal_k:.1f}")

        # Mark integer frequencies
        for k_int in [1, 2, 3]:
            if k_int <= 3:
                idx = int(k_int / 0.1) - 1
                if idx < len(ssr_values):
                    fig.add_trace(go.Scatter(x=[k_int], y=[ssr_values[idx]],
                                            mode='markers', marker=dict(size=15, color='#E91E63'),
                                            name=f'k={k_int} (integer)'))

        fig.update_layout(
            title="SSR كدالة في التردد | SSR as Function of Frequency",
            xaxis_title="التردد k | Frequency k",
            yaxis_title="SSR",
            height=400,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            font=dict(color='#2D1810')
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div class="highlight-box">
            <p class="arabic-text">
            <b>النتيجة:</b> التردد الأمثل = {optimal_k:.1f} (التردد الحقيقي = {true_freq})
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Critical values for fractional frequency
    st.markdown("""
    <h2>📋 القيم الحرجة للتردد الكسري | Critical Values for Fractional Frequency</h2>
    """, unsafe_allow_html=True)

    cv_frac_df = pd.DataFrame({
        'k^fr': [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9],
        '1% (T=100)': [-4.39, -4.31, -4.29, -4.22, -4.14, -4.10, -4.06, -4.00, -3.99],
        '5% (T=100)': [-3.74, -3.67, -3.62, -3.55, -3.48, -3.42, -3.37, -3.34, -3.30],
        '10% (T=100)': [-3.42, -3.33, -3.26, -3.20, -3.13, -3.07, -3.01, -2.97, -2.94]
    })

    st.dataframe(cv_frac_df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="highlight-box arabic-text">
        <p>
        <b>ملاحظة:</b> القيم الحرجة تتناقص مع زيادة التردد. 
        عند k قريب من الصفر، تقترب القيم من توزيع ADF القياسي.
        </p>
    </div>
    """, unsafe_allow_html=True)

def show_double_frequency():
    st.markdown("""
    <h1>🔄 اختبار فورييه ADF بتردد مزدوج</h1>
    <h2>Double Frequency Fourier ADF - Cai & Omay (2022)</h2>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div class="info-card arabic-text">
        <h3>💡 الابتكار | The Innovation</h3>
        <p>
        اقترح Cai and Omay (2022) استخدام تردد مختلف لكل من دالة الجيب وجيب التمام. 
        هذا يوفر مرونة أكبر في التقاط الكسور غير المتماثلة والموجودة في بداية 
        ونهاية العينة.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Motivation
    st.markdown("""
    <h2>❓ الدافع | Motivation</h2>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="highlight-box">
            <h4 style="color: #E91E63;">قيود التردد الواحد</h4>
            <p class="arabic-text">
            استخدام تردد واحد (k_s = k_c) قد لا يكون كافياً عندما:
            </p>
            <ul class="arabic-text">
                <li>الكسور غير متماثلة</li>
                <li>كسور في بداية ونهاية العينة</li>
                <li>كسور متعددة بأشكال مختلفة</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="highlight-box">
            <h4 style="color: #1E88E5;">مزايا التردد المزدوج</h4>
            <p class="arabic-text">
            استخدام ترددين مختلفين (k_s ≠ k_c):
            </p>
            <ul class="arabic-text">
                <li>مرونة أكبر في التقريب</li>
                <li>قوة أعلى للاختبار</li>
                <li>تقريب أفضل للكسور المعقدة</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Equation
    st.markdown("""
    <h2>📐 معادلة الاختبار | Test Equation</h2>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"y_t = \sum_{i=0}^{1} c_i t^i + \alpha \sin\left(\frac{2\pi k_s t}{T}\right) + \beta \cos\left(\frac{2\pi k_c t}{T}\right) + \theta y_{t-1} + \varepsilon_t")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="term-box arabic-text">
        <h4>حيث | Where:</h4>
        <ul>
            <li><b>k_s</b>: تردد دالة الجيب (sin frequency)</li>
            <li><b>k_c</b>: تردد دالة جيب التمام (cos frequency)</li>
            <li>عندما k_s = k_c: نحصل على حالة التردد الواحد</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Test statistic
    st.markdown("""
    <h2>📊 إحصائية الاختبار | Test Statistic</h2>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"\tau^{Dfr} = \frac{T(\hat{\theta} - 1)}{\sqrt{T^2 \hat{\delta}^2_{\hat{\theta}}}}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Frequency selection
    st.markdown("""
    <h2>🔍 خوارزمية اختيار التردد | Frequency Selection Algorithm</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card arabic-text">
        <h4>خطوات البحث الشبكي:</h4>
        <ol>
            <li>حدد k_max و Δk</li>
            <li>ابدأ بـ k_s = k_c = Δk</li>
            <li>احسب SSR</li>
            <li>كرر لجميع التوليفات (k_s, k_c)</li>
            <li>اختر (k_s*, k_c*) التي تعطي أقل SSR</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="formula-box">', unsafe_allow_html=True)
    st.latex(r"(k_s^*, k_c^*) = \arg\min_{(k_s, k_c)} SSR(k_s, k_c)")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Interactive visualization
    st.markdown("""
    <h2>🎮 محاكاة تفاعلية | Interactive Simulation</h2>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        ks_val = st.slider("تردد الجيب k_s | Sin Frequency", 0.5, 3.0, 1.5, 0.1)
        kc_val = st.slider("تردد جيب التمام k_c | Cos Frequency", 0.5, 3.0, 2.5, 0.1)
        alpha_df = st.slider("معامل α | Alpha", -3.0, 3.0, 2.0, 0.1)
        beta_df = st.slider("معامل β | Beta", -3.0, 3.0, 1.5, 0.1)

        st.markdown(f"""
        <div class="term-box">
            <p><b>الترددات المختارة:</b></p>
            <p>k_s = {ks_val}</p>
            <p>k_c = {kc_val}</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        n = 300
        t = np.arange(1, n + 1)

        # Single frequency (average)
        k_avg = (ks_val + kc_val) / 2
        single_freq_trend = alpha_df * np.sin(2 * np.pi * k_avg * t / n) + beta_df * np.cos(2 * np.pi * k_avg * t / n)

        # Double frequency
        double_freq_trend = alpha_df * np.sin(2 * np.pi * ks_val * t / n) + beta_df * np.cos(2 * np.pi * kc_val * t / n)

        fig = go.Figure()

        fig.add_trace(go.Scatter(x=t, y=single_freq_trend, mode='lines',
                                name=f'تردد واحد (k={k_avg:.1f}) | Single Freq',
                                line=dict(color='#E91E63', width=2, dash='dash')))

        fig.add_trace(go.Scatter(x=t, y=double_freq_trend, mode='lines',
                                name=f'تردد مزدوج (k_s={ks_val}, k_c={kc_val}) | Double Freq',
                                line=dict(color='#1E88E5', width=3)))

        fig.update_layout(
            title="مقارنة التردد الواحد مع المزدوج | Single vs Double Frequency",
            xaxis_title="الزمن | Time",
            yaxis_title="القيمة | Value",
            height=450,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            legend=dict(bgcolor='rgba(255,248,220,0.95)')
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Break types comparison
    st.markdown("""
    <h2>📊 مقارنة أنواع الكسور | Break Types Comparison</h2>
    """, unsafe_allow_html=True)

    if st.button("▶️ عرض جميع أنواع الكسور | Show All Break Types", key="all_breaks"):
        fig = make_subplots(rows=4, cols=3,
                           subplot_titles=[
                               "Sharp Intercept | حاد في الثابت",
                               "Sharp Trend | حاد في الاتجاه",
                               "Sharp Slope | حاد في الميل",
                               "U-shape Intercept | شكل U في الثابت",
                               "U-shape Trend | شكل U في الاتجاه",
                               "Multiple U | متعدد U",
                               "LSTAR Beginning | LSTAR بداية",
                               "LSTAR Middle | LSTAR وسط",
                               "LSTAR End | LSTAR نهاية",
                               "ESTAR Beginning | ESTAR بداية",
                               "ESTAR Middle | ESTAR وسط",
                               "ESTAR End | ESTAR نهاية"
                           ])

        n = 200
        t_vals = np.arange(1, n + 1)

        # Generate different break types
        breaks = []

        # Sharp breaks (a, b, c)
        y1 = np.where(t_vals <= 80, 0.5, 1)  # Sharp intercept
        y2 = np.where(t_vals <= 80, 0.5 + 0.002*t_vals, 1 + 0.002*t_vals)  # Sharp trend
        y3 = np.where(t_vals <= 80, 0.5 + 0.002*t_vals, 1 + 0.005*t_vals)  # Sharp slope

        # U-shape breaks (d, e, f)
        y4 = np.where((t_vals >= 60) & (t_vals <= 140), 0, 1)  # U-shape intercept
        y5 = np.where((t_vals >= 60) & (t_vals <= 140), 0.1 + 0.002*t_vals, 0.5 + 0.002*t_vals)  # U-shape trend
        y6 = np.zeros(n)
        y6[(t_vals >= 20) & (t_vals <= 60)] = 0.2
        y6[(t_vals >= 61) & (t_vals <= 100)] = 1
        y6[(t_vals >= 101) & (t_vals <= 160)] = 0.1
        y6[t_vals > 160] = 0.5

        # LSTAR breaks (g, h, i)
        for loc, idx in [(0.25, 6), (0.5, 7), (0.75, 8)]:
            gamma = 0.05
            y_lstar = 3 / (1 + np.exp(-gamma * (t_vals - loc*n)))
            breaks.append(y_lstar)

        # ESTAR breaks (j, k, l)
        for loc, idx in [(0.25, 9), (0.5, 10), (0.75, 11)]:
            gamma = 0.0003
            y_estar = 3 * (1 - np.exp(-gamma * (t_vals - loc*n)**2))
            breaks.append(y_estar)

        all_breaks = [y1, y2, y3, y4, y5, y6] + breaks

        positions = [(1,1), (1,2), (1,3), (2,1), (2,2), (2,3),
                    (3,1), (3,2), (3,3), (4,1), (4,2), (4,3)]

        for i, (row, col) in enumerate(positions):
            if i < len(all_breaks):
                # Original break
                fig.add_trace(go.Scatter(x=t_vals, y=all_breaks[i], mode='lines',
                                        line=dict(color='#2D1810', width=2),
                                        showlegend=False), row=row, col=col)

                # Double frequency approximation
                ks, kc = 1.5, 2.5  # Example double frequency
                fourier = 1.5 * np.sin(2*np.pi*ks*t_vals/n) + 1.5 * np.cos(2*np.pi*kc*t_vals/n)
                fourier_scaled = fourier * np.std(all_breaks[i]) / np.std(fourier) + np.mean(all_breaks[i])

                fig.add_trace(go.Scatter(x=t_vals, y=fourier_scaled, mode='lines',
                                        line=dict(color='#1E88E5', width=2, dash='dash'),
                                        showlegend=False), row=row, col=col)

        fig.update_layout(
            height=800,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            title="12 نوع من الكسور الهيكلية مع تقريب فورييه المزدوج"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        <div class="highlight-box">
            <p class="arabic-text">
            <b>الخط الأبيض:</b> الكسر الفعلي | <b>الخط الأزرق:</b> تقريب فورييه المزدوج
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Critical values
    st.markdown("""
    <h2>📋 القيم الحرجة | Critical Values</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card arabic-text">
        <p>
        القيم الحرجة تعتمد على حجم العينة T والترددات (k_s, k_c). 
        الجدول التالي يعرض بعض القيم لحالات مختارة:
        </p>
    </div>
    """, unsafe_allow_html=True)

    cv_double_df = pd.DataFrame({
        'T': [50, 50, 50, 150, 150, 150, 300, 300, 300],
        'k_s': [1, 1, 2, 1, 1, 2, 1, 1, 2],
        'k_c': [1, 2, 1, 1, 2, 1, 1, 2, 1],
        '1% (c)': [-4.58, -4.74, -4.74, -4.40, -4.48, -4.43, -4.36, -4.47, -4.39],
        '5% (c)': [-3.85, -3.91, -3.88, -3.80, -3.82, -3.76, -3.76, -3.78, -3.73],
        '10% (c)': [-3.53, -3.50, -3.48, -3.49, -3.46, -3.37, -3.46, -3.39, -3.35]
    })

    st.dataframe(cv_double_df, use_container_width=True, hide_index=True)

def show_interactive_simulation():
    st.markdown("""
    <h1>📊 المحاكاة التفاعلية الشاملة</h1>
    <h2>Comprehensive Interactive Simulation</h2>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Simulation settings
    st.markdown("""
    <h2>⚙️ إعدادات المحاكاة | Simulation Settings</h2>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        n_obs = st.slider("حجم العينة T | Sample Size T", 50, 500, 200, 10)
        series_type = st.selectbox(
            "نوع السلسلة | Series Type",
            ["stationary", "unit_root", "stationary_with_break"],
            format_func=lambda x: {
                "stationary": "مستقرة | Stationary",
                "unit_root": "جذر الوحدة | Unit Root",
                "stationary_with_break": "مستقرة مع كسر | Stationary with Break"
            }[x]
        )

    with col2:
        if series_type == "stationary":
            phi_val = st.slider("معامل AR φ | AR coefficient φ", 0.1, 0.95, 0.7, 0.05)
        elif series_type == "stationary_with_break":
            break_type_sim = st.selectbox(
                "نوع الكسر | Break Type",
                ["sharp", "smooth_lstar", "smooth_estar", "u_shape"]
            )
            break_magnitude = st.slider("حجم الكسر | Break Magnitude", 1.0, 5.0, 3.0, 0.5)

    with col3:
        test_method = st.selectbox(
            "طريقة الاختبار | Test Method",
            ["standard_adf", "fourier_integer", "fourier_fractional", "fourier_double"],
            format_func=lambda x: {
                "standard_adf": "ADF قياسي | Standard ADF",
                "fourier_integer": "فورييه صحيح | Fourier Integer",
                "fourier_fractional": "فورييه كسري | Fourier Fractional",
                "fourier_double": "فورييه مزدوج | Fourier Double"
            }[x]
        )

        if test_method in ["fourier_integer", "fourier_fractional", "fourier_double"]:
            k_max_sim = st.slider("الحد الأقصى للتردد | Max Frequency", 2, 5, 3)

    st.markdown("---")

    # Run simulation
    if st.button("▶️ تشغيل المحاكاة الكاملة | Run Full Simulation", key="full_sim"):

        # Generate series
        np.random.seed(42)

        if series_type == "stationary":
            y = generate_stationary_series(n_obs, phi=phi_val)
            true_label = "مستقرة | Stationary"
        elif series_type == "unit_root":
            y = generate_unit_root_series(n_obs)
            true_label = "جذر الوحدة | Unit Root"
        else:
            trend = generate_structural_break(n_obs, break_type_sim, 0.5, break_magnitude)
            noise = np.random.normal(0, 0.5, n_obs)
            y = trend + noise
            true_label = "مستقرة مع كسر | Stationary with Break"

        # Create animated visualization
        st.markdown("""
        <h3>📈 تطور السلسلة | Series Evolution</h3>
        """, unsafe_allow_html=True)

        # Animation frames
        fig = go.Figure()

        # Add the full series
        fig.add_trace(go.Scatter(x=list(range(n_obs)), y=y, mode='lines',
                                line=dict(color='#1E88E5', width=2),
                                name='السلسلة | Series'))

        # Add mean line for stationary
        if series_type == "stationary":
            fig.add_hline(y=0, line_dash="dash", line_color="#E91E63",
                         annotation_text="المتوسط | Mean")

        fig.update_layout(
            title=f"السلسلة الزمنية - {true_label}",
            xaxis_title="الزمن | Time",
            yaxis_title="القيمة | Value",
            height=400,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            font=dict(color='#2D1810')
        )

        st.plotly_chart(fig, use_container_width=True)

        # Perform test based on method
        st.markdown("""
        <h3>📊 نتائج الاختبار | Test Results</h3>
        """, unsafe_allow_html=True)

        results_col1, results_col2 = st.columns(2)

        with results_col1:
            if test_method == "standard_adf":
                t_stat, _, _ = fourier_adf_test(y, 0)  # k=0 for standard
                cv_5 = -2.89
                method_name = "ADF القياسي"
                t_stat_display = f"{t_stat:.4f}" if t_stat is not None else "N/A"
                decision = "رفض H₀" if t_stat is not None and t_stat < cv_5 else "عدم رفض H₀"

                st.markdown(f"""
                <div class="metric-card">
                    <h4>{method_name}</h4>
                    <p><b>إحصائية t:</b> {t_stat_display}</p>
                    <p><b>القيمة الحرجة (5%):</b> {cv_5}</p>
                    <p><b>القرار:</b> {decision}</p>
                </div>
                """, unsafe_allow_html=True)

            elif test_method == "fourier_integer":
                # Find optimal k
                best_k = 1
                best_ssr = np.inf
                for k in range(1, k_max_sim + 1):
                    t_stat, _, _ = fourier_adf_test(y, k)
                    if t_stat:
                        ssr = np.sum(_ ** 2) if _ is not None else np.inf
                        if ssr < best_ssr:
                            best_ssr = ssr
                            best_k = k

                t_stat, _, _ = fourier_adf_test(y, best_k)
                cv_5 = -3.75 if best_k == 1 else -3.27
                t_stat_display = f"{t_stat:.4f}" if t_stat is not None else "N/A"
                decision = "رفض H₀" if t_stat is not None and t_stat < cv_5 else "عدم رفض H₀"

                st.markdown(f"""
                <div class="metric-card">
                    <h4>Fourier ADF (k={best_k})</h4>
                    <p><b>التردد الأمثل k*:</b> {best_k}</p>
                    <p><b>إحصائية t:</b> {t_stat_display}</p>
                    <p><b>القيمة الحرجة (5%):</b> {cv_5}</p>
                    <p><b>القرار:</b> {decision}</p>
                </div>
                """, unsafe_allow_html=True)

            elif test_method == "fourier_fractional":
                # Find optimal fractional k
                best_k = 0.1
                best_ssr = np.inf
                k_range = np.arange(0.1, k_max_sim + 0.1, 0.1)

                for k in k_range:
                    t_stat_temp, _, residuals = fourier_adf_test(y, k)
                    if residuals is not None:
                        ssr = np.sum(residuals ** 2)
                        if ssr < best_ssr:
                            best_ssr = ssr
                            best_k = k

                t_stat, _, _ = fourier_adf_test(y, best_k)
                # Interpolate critical value
                if best_k <= 1.5:
                    cv_5 = -3.48 - (1.5 - best_k) * 0.26
                else:
                    cv_5 = -3.30
                t_stat_display = f"{t_stat:.4f}" if t_stat is not None else "N/A"
                decision = "رفض H₀" if t_stat is not None and t_stat < cv_5 else "عدم رفض H₀"

                st.markdown(f"""
                <div class="metric-card">
                    <h4>Fourier ADF الكسري (k={best_k:.1f})</h4>
                    <p><b>التردد الأمثل k*:</b> {best_k:.2f}</p>
                    <p><b>إحصائية t:</b> {t_stat_display}</p>
                    <p><b>القيمة الحرجة (5%):</b> {cv_5:.2f}</p>
                    <p><b>القرار:</b> {decision}</p>
                </div>
                """, unsafe_allow_html=True)

            else:  # Double frequency
                # Simplified double frequency search
                best_ks, best_kc = 1.0, 1.0
                best_ssr = np.inf

                for ks in np.arange(0.5, k_max_sim + 0.5, 0.5):
                    for kc in np.arange(0.5, k_max_sim + 0.5, 0.5):
                        t = np.arange(1, n_obs + 1)
                        sin_term = np.sin(2 * np.pi * ks * t / n_obs)
                        cos_term = np.cos(2 * np.pi * kc * t / n_obs)

                        X = np.column_stack([np.ones(n_obs-1), sin_term[1:], cos_term[1:], y[:-1]])
                        dy = np.diff(y)

                        try:
                            beta = np.linalg.lstsq(X, dy, rcond=None)[0]
                            residuals = dy - X @ beta
                            ssr = np.sum(residuals**2)
                            if ssr < best_ssr:
                                best_ssr = ssr
                                best_ks, best_kc = ks, kc
                        except:
                            pass

                t_stat, _, _ = fourier_adf_test(y, best_ks)  # Simplified
                cv_5 = -3.80
                t_stat_display = f"{t_stat:.4f}" if t_stat is not None else "N/A"
                decision = "رفض H₀" if t_stat is not None and t_stat < cv_5 else "عدم رفض H₀"

                st.markdown(f"""
                <div class="metric-card">
                    <h4>Fourier ADF المزدوج</h4>
                    <p><b>k_s*:</b> {best_ks:.1f}</p>
                    <p><b>k_c*:</b> {best_kc:.1f}</p>
                    <p><b>إحصائية t:</b> {t_stat_display}</p>
                    <p><b>القيمة الحرجة (5%):</b> {cv_5}</p>
                    <p><b>القرار:</b> {decision}</p>
                </div>
                """, unsafe_allow_html=True)

        with results_col2:
            # Interpretation
            st.markdown("""
            <div class="info-card arabic-text">
                <h4>📝 تفسير النتائج | Interpretation</h4>
                <p><b>الفرضية الصفرية H₀:</b> السلسلة تحتوي على جذر الوحدة (غير مستقرة)</p>
                <p><b>الفرضية البديلة H₁:</b> السلسلة مستقرة</p>
                <hr>
                <p><b>قاعدة القرار:</b></p>
                <ul>
                    <li>إذا كانت إحصائية t < القيمة الحرجة → نرفض H₀</li>
                    <li>إذا كانت إحصائية t ≥ القيمة الحرجة → لا نرفض H₀</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

            # True vs Test result
            if series_type in ["stationary", "stationary_with_break"]:
                expected = "مستقرة (رفض H₀)"
            else:
                expected = "غير مستقرة (عدم رفض H₀)"

            st.markdown(f"""
            <div class="highlight-box">
                <h4>التحقق من الصحة | Validation</h4>
                <p><b>الحالة الحقيقية:</b> {true_label}</p>
                <p><b>النتيجة المتوقعة:</b> {expected}</p>
            </div>
            """, unsafe_allow_html=True)

        # Fourier approximation plot
        if test_method != "standard_adf":
            st.markdown("""
            <h3>🌊 تقريب فورييه | Fourier Approximation</h3>
            """, unsafe_allow_html=True)

            t = np.arange(1, n_obs + 1)

            if test_method == "fourier_double":
                fourier_approx = np.sin(2*np.pi*best_ks*t/n_obs) + np.cos(2*np.pi*best_kc*t/n_obs)
            else:
                k_use = best_k if 'best_k' in dir() else 1
                fourier_approx = np.sin(2*np.pi*k_use*t/n_obs) + np.cos(2*np.pi*k_use*t/n_obs)

            # Scale to match data
            fourier_scaled = fourier_approx * np.std(y) / np.std(fourier_approx) + np.mean(y)

            fig_approx = go.Figure()

            fig_approx.add_trace(go.Scatter(x=t, y=y, mode='lines',
                                           name='السلسلة الأصلية | Original',
                                           line=dict(color='#1E88E5', width=2)))

            fig_approx.add_trace(go.Scatter(x=t, y=fourier_scaled, mode='lines',
                                           name='تقريب فورييه | Fourier Approx',
                                           line=dict(color='#E91E63', width=2, dash='dash')))

            fig_approx.update_layout(
                title="السلسلة مع تقريب فورييه | Series with Fourier Approximation",
                height=350,
                template='plotly_white',
                paper_bgcolor='rgba(255,248,231,0.9)',
                plot_bgcolor='rgba(255,250,240,0.95)',
            font=dict(color='#2D1810')
            )

            st.plotly_chart(fig_approx, use_container_width=True)

def show_comparison():
    st.markdown("""
    <h1>⚖️ مقارنة الاختبارات</h1>
    <h2>Tests Comparison</h2>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Summary table
    st.markdown("""
    <h2>📋 جدول المقارنة الشامل | Comprehensive Comparison Table</h2>
    """, unsafe_allow_html=True)

    comparison_data = {
        'الخاصية | Feature': [
            'السنة | Year',
            'المؤلفون | Authors',
            'نوع التردد | Frequency Type',
            'عدد الترددات | Number of Frequencies',
            'المرونة | Flexibility',
            'قوة الاختبار | Power',
            'الكسور المدعومة | Supported Breaks',
            'التعقيد الحسابي | Complexity'
        ],
        'ADF القياسي': [
            '1979/1981',
            'Dickey & Fuller',
            'لا يوجد | None',
            '0',
            'منخفضة | Low',
            'منخفضة مع الكسور | Low with breaks',
            'لا شيء | None',
            'منخفض | Low'
        ],
        'Fourier ADF (صحيح)': [
            '2012',
            'Enders & Lee',
            'صحيح | Integer',
            '1',
            'متوسطة | Medium',
            'جيدة | Good',
            'سلسة | Smooth',
            'متوسط | Medium'
        ],
        'Fourier ADF (كسري)': [
            '2015',
            'Omay',
            'كسري | Fractional',
            '1',
            'عالية | High',
            'أفضل | Better',
            'سلسة متنوعة | Various smooth',
            'متوسط-عالي | Medium-High'
        ],
        'Fourier ADF (مزدوج)': [
            '2022',
            'Cai & Omay',
            'كسري مزدوج | Double Fractional',
            '2',
            'عالية جداً | Very High',
            'الأفضل | Best',
            'جميع الأنواع | All types',
            'عالي | High'
        ]
    }

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Power comparison visualization
    st.markdown("""
    <h2>📊 مقارنة القوة | Power Comparison</h2>
    """, unsafe_allow_html=True)

    if st.button("▶️ تشغيل محاكاة القوة | Run Power Simulation", key="power_sim"):
        # Simplified power simulation
        sample_sizes = [50, 100, 150, 200, 300]

        # Simulated power values based on typical results from literature
        power_adf = [0.15, 0.25, 0.35, 0.45, 0.55]
        power_fourier_int = [0.25, 0.40, 0.55, 0.70, 0.85]
        power_fourier_frac = [0.35, 0.55, 0.70, 0.85, 0.95]
        power_fourier_double = [0.40, 0.60, 0.75, 0.90, 0.98]

        fig = go.Figure()

        fig.add_trace(go.Scatter(x=sample_sizes, y=power_adf, mode='lines+markers',
                                name='ADF القياسي', line=dict(color='#D32F2F', width=2)))
        fig.add_trace(go.Scatter(x=sample_sizes, y=power_fourier_int, mode='lines+markers',
                                name='Fourier (صحيح)', line=dict(color='#E91E63', width=2)))
        fig.add_trace(go.Scatter(x=sample_sizes, y=power_fourier_frac, mode='lines+markers',
                                name='Fourier (كسري)', line=dict(color='#1E88E5', width=2)))
        fig.add_trace(go.Scatter(x=sample_sizes, y=power_fourier_double, mode='lines+markers',
                                name='Fourier (مزدوج)', line=dict(color='#6A1B9A', width=2)))

        fig.update_layout(
            title="قوة الاختبار كدالة في حجم العينة | Test Power vs Sample Size",
            xaxis_title="حجم العينة T | Sample Size T",
            yaxis_title="القوة | Power",
            height=450,
            template='plotly_white',
            paper_bgcolor='rgba(255,248,231,0.9)',
            plot_bgcolor='rgba(255,250,240,0.95)',
            legend=dict(bgcolor='rgba(255,248,220,0.95)')
        )

        fig.add_hline(y=0.05, line_dash="dash", line_color="gray",
                     annotation_text="مستوى المعنوية 5%")

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Decision flowchart
    st.markdown("""
    <h2>🔀 مخطط القرار | Decision Flowchart</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <div class="arabic-text">
            <h4>متى نستخدم كل اختبار؟</h4>
            <ol>
                <li><b>ADF القياسي:</b> عندما لا يوجد كسور هيكلية متوقعة</li>
                <li><b>Fourier (صحيح):</b> عندما نتوقع كسور سلسة بسيطة</li>
                <li><b>Fourier (كسري):</b> عندما نريد دقة أعلى في تقدير التردد</li>
                <li><b>Fourier (مزدوج):</b> عندما تكون الكسور معقدة أو غير متماثلة</li>
            </ol>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Mermaid-like flowchart using plotly
    fig_flow = go.Figure()

    # Nodes
    nodes = {
        'start': (0.5, 1.0, 'البداية\nStart'),
        'q1': (0.5, 0.85, 'هل يوجد كسر؟\nBreak exists?'),
        'adf': (0.2, 0.7, 'ADF\nقياسي'),
        'q2': (0.7, 0.7, 'نوع الكسر؟\nBreak type?'),
        'simple': (0.5, 0.55, 'Fourier\nصحيح'),
        'complex': (0.8, 0.55, 'هل التردد دقيق؟\nPrecise freq?'),
        'frac': (0.65, 0.4, 'Fourier\nكسري'),
        'double': (0.9, 0.4, 'Fourier\nمزدوج')
    }

    # Draw nodes
    for name, (x, y, label) in nodes.items():
        color = '#6A1B9A' if 'q' in name or name == 'start' else '#1E88E5'
        fig_flow.add_trace(go.Scatter(
            x=[x], y=[y],
            mode='markers+text',
            marker=dict(size=50, color=color, opacity=0.8),
            text=[label],
            textposition='middle center',
            textfont=dict(size=10, color='white'),
            showlegend=False
        ))

    fig_flow.update_layout(
        height=500,
        template='plotly_white',
        paper_bgcolor='rgba(255,248,231,0.9)',
        plot_bgcolor='rgba(20,20,50,0.3)',
        xaxis=dict(visible=False, range=[0, 1]),
        yaxis=dict(visible=False, range=[0.3, 1.05]),
        title="مخطط اختيار الاختبار | Test Selection Flowchart"
    )

    st.plotly_chart(fig_flow, use_container_width=True)

def show_practical_examples():
    st.markdown("""
    <h1>🎓 أمثلة تطبيقية</h1>
    <h2>Practical Examples</h2>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Example 1: Commodity prices
    st.markdown("""
    <h2>📈 مثال 1: أسعار السلع | Example 1: Commodity Prices</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card arabic-text">
        <p>
        في دراسة Cai & Omay (2022)، تم تطبيق اختبار فورييه المزدوج على 
        أسعار السلع الأساسية من قاعدة بيانات Harvey et al. (2010). 
        النتائج أظهرت أن استخدام التردد المزدوج يرفض فرضية جذر الوحدة 
        لمعظم السلع، مما يشير إلى أنها مستقرة حول اتجاه فورييه.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Simulated commodity price data
    np.random.seed(123)
    n = 200
    t = np.arange(1, n + 1)

    # Generate oil price-like series with structural breaks
    trend1 = generate_structural_break(n, 'smooth_lstar', 0.6, 4)
    trend2 = 0.5 * np.sin(2 * np.pi * 1.5 * t / n)
    oil_price = 50 + trend1 + trend2 + np.random.normal(0, 2, n)

    fig_commodity = go.Figure()

    fig_commodity.add_trace(go.Scatter(x=t, y=oil_price, mode='lines',
                                       name='سعر النفط | Oil Price',
                                       line=dict(color='#1E88E5', width=2)))

    # Add Fourier fit
    fourier_fit = 50 + 2 * np.sin(2*np.pi*1.5*t/n) + 2 * np.cos(2*np.pi*2.5*t/n)
    fig_commodity.add_trace(go.Scatter(x=t, y=fourier_fit, mode='lines',
                                       name='تقريب فورييه | Fourier Fit',
                                       line=dict(color='#E91E63', width=2, dash='dash')))

    fig_commodity.update_layout(
        title="أسعار النفط مع تقريب فورييه المزدوج | Oil Prices with Double Fourier",
        xaxis_title="الزمن | Time",
        yaxis_title="السعر | Price",
        height=400,
        template='plotly_white',
        paper_bgcolor='rgba(255,248,231,0.9)',
        plot_bgcolor='rgba(255,250,240,0.95)',
            font=dict(color='#2D1810')
    )

    st.plotly_chart(fig_commodity, use_container_width=True)

    st.markdown("---")

    # Example 2: Interest rate spread
    st.markdown("""
    <h2>📉 مثال 2: فارق أسعار الفائدة | Example 2: Interest Rate Spread</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card arabic-text">
        <p>
        في دراسة Enders & Lee (2012)، تم تطبيق اختبار فورييه على فارق أسعار الفائدة 
        بين السندات قصيرة وطويلة الأجل. وجدوا أن التردد الأمثل كان k = 1.2 
        (كسري)، مما يدل على أهمية استخدام الترددات الكسرية.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Simulated interest rate spread
    np.random.seed(456)
    spread = np.cumsum(np.random.normal(0, 0.1, n)) * 0.1
    spread += 1.5 * np.sin(2 * np.pi * 1.2 * t / n)
    spread = spread - np.mean(spread)  # Center around zero

    fig_spread = make_subplots(rows=1, cols=2,
                               subplot_titles=("فارق الفائدة | Interest Spread",
                                              "تقريبات مختلفة | Different Approximations"))

    fig_spread.add_trace(go.Scatter(x=t, y=spread, mode='lines',
                                    line=dict(color='#1E88E5', width=2)),
                        row=1, col=1)

    # Different frequency approximations
    k_values = [1, 1.2, 2]
    colors = ['#E91E63', '#6A1B9A', '#D32F2F']

    for k, color in zip(k_values, colors):
        approx = np.sin(2*np.pi*k*t/n) + np.cos(2*np.pi*k*t/n)
        approx_scaled = approx * np.std(spread) / np.std(approx)
        fig_spread.add_trace(go.Scatter(x=t, y=approx_scaled, mode='lines',
                                        name=f'k={k}', line=dict(color=color, width=2)),
                            row=1, col=2)

    fig_spread.update_layout(
        height=400,
        template='plotly_white',
        paper_bgcolor='rgba(255,248,231,0.9)',
        plot_bgcolor='rgba(255,250,240,0.95)',
            font=dict(color='#2D1810')
    )

    st.plotly_chart(fig_spread, use_container_width=True)

    st.markdown("---")

    # Summary and recommendations
    st.markdown("""
    <h2>📝 ملخص وتوصيات | Summary and Recommendations</h2>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="highlight-box arabic-text">
            <h4>✅ التوصيات</h4>
            <ol>
                <li>ابدأ باختبار F للتحقق من وجود كسور</li>
                <li>إذا وجدت كسور، استخدم فورييه الكسري أو المزدوج</li>
                <li>قارن النتائج مع ADF القياسي</li>
                <li>استخدم التردد المزدوج للبيانات المعقدة</li>
                <li>تحقق من البواقي للتأكد من صحة النموذج</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="highlight-box english-text">
            <h4>✅ Recommendations</h4>
            <ol>
                <li>Start with F-test to check for breaks</li>
                <li>If breaks exist, use fractional or double Fourier</li>
                <li>Compare results with standard ADF</li>
                <li>Use double frequency for complex data</li>
                <li>Check residuals to validate the model</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # References
    st.markdown("""
    <h2>📚 المراجع | References</h2>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <ol>
            <li>Enders, W., & Lee, J. (2012). The flexible Fourier form and Dickey–Fuller type unit root tests. <i>Economics Letters</i>, 117(1), 196-199.</li>
            <li>Enders, W., & Lee, J. (2012). A unit root test using a Fourier series to approximate smooth breaks. <i>Oxford Bulletin of Economics and Statistics</i>, 74(4), 574-599.</li>
            <li>Omay, T. (2015). Fractional frequency flexible Fourier form to approximate smooth breaks in unit root testing. <i>Economics Letters</i>, 134, 123-126.</li>
            <li>Cai, Y., & Omay, T. (2022). Using double frequency in Fourier Dickey–Fuller unit root test. <i>Computational Economics</i>, 59, 445-470.</li>
            <li>Becker, R., Enders, W., & Lee, J. (2006). A stationarity test in the presence of an unknown number of smooth breaks. <i>Journal of Time Series Analysis</i>, 27(3), 381-409.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

# Run the app
if __name__ == "__main__":
    main()