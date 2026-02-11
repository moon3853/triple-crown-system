import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ==========================================
# 1. 페이지 설정
# ==========================================
st.set_page_config(
    page_title="Triple Crown Asset Allocation System",
    page_icon="👑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 스타일 커스텀
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        border-radius: 5px 5px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. 데이터 로드 및 전처리
# ==========================================
@st.cache_data
def load_data(start_date, end_date):
    tickers = ['QQQ', 'TQQQ', 'GLD', '^TNX', '^VIX']
    real_start = pd.to_datetime(start_date) - timedelta(days=200)
    data = yf.download(tickers, start=real_start, end=end_date, threads=False)
    
    if 'Adj Close' in data.columns:
        df = data['Adj Close']
    else:
        df = data['Close']
    
    df.columns = [c.replace('^', '') for c in df.columns]
    return df

def add_indicators(df):
    data = df.copy()
    data['TNX_MA20'] = data['TNX'].rolling(window=20).mean()
    data['QQQ_MA120'] = data['QQQ'].rolling(window=120).mean()
    
    delta = data['QQQ'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    return data.dropna()

# ==========================================
# 3. 핵심 알고리즘
# ==========================================
def run_strategy(df_in):
    df = df_in.copy()
    
    w_tqqq = []
    w_qqq = []
    w_gld = []
    
    sensor_tnx = []
    sensor_vix = []
    sensor_trend = []
    regime_log = []

    for i in range(len(df)):
        try:
            cur_tnx = df['TNX'].iloc[i].item()
            cur_tnx_ma = df['TNX_MA20'].iloc[i].item()
            cur_vix = df['VIX'].iloc[i].item()
            cur_qqq = df['QQQ'].iloc[i].item()
            cur_qqq_ma = df['QQQ_MA120'].iloc[i].item()
            cur_rsi = df['RSI'].iloc[i].item()
        except:
            cur_tnx = df['TNX'].iloc[i]
            cur_tnx_ma = df['TNX_MA20'].iloc[i]
            cur_vix = df['VIX'].iloc[i]
            cur_qqq = df['QQQ'].iloc[i]
            cur_qqq_ma = df['QQQ_MA120'].iloc[i]
            cur_rsi = df['RSI'].iloc[i]

        is_tnx_danger = cur_tnx > cur_tnx_ma
        is_vix_danger = cur_vix > 20
        is_trend_broken = cur_qqq < cur_qqq_ma

        sensor_tnx.append("🚨 위험" if is_tnx_danger else "✅ 안전")
        sensor_vix.append("🚨 위험" if is_vix_danger else "✅ 안전")
        sensor_trend.append("📉 붕괴" if is_trend_broken else "📈 상승")

        risk_score = 0
        if is_tnx_danger: risk_score += 1
        if is_vix_danger: risk_score += 1
        if is_trend_broken: risk_score += 1

        if risk_score >= 2:
            w_tqqq.append(0.0); w_qqq.append(0.0); w_gld.append(1.0)
            regime_log.append("🛡️ Crisis Defense (Gold)")
            
        elif risk_score == 0 or risk_score == 1:
            if cur_rsi > 75:
                w_tqqq.append(0.0); w_qqq.append(1.0); w_gld.append(0.0)
                regime_log.append("⚠️ Overheated (QQQ)")
            else:
                w_tqqq.append(1.0); w_qqq.append(0.0); w_gld.append(0.0)
                regime_log.append("🚀 Growth (TQQQ)")

    df['W_TQQQ'] = pd.Series(w_tqqq, index=df.index).shift(1).fillna(0.0)
    df['W_QQQ'] = pd.Series(w_qqq, index=df.index).shift(1).fillna(1.0)
    df['W_GLD'] = pd.Series(w_gld, index=df.index).shift(1).fillna(0.0)
    
    df['Sensor_TNX'] = sensor_tnx
    df['Sensor_VIX'] = sensor_vix
    df['Sensor_Trend'] = sensor_trend
    df['Regime'] = regime_log

    df['Port_Ret'] = (df['W_TQQQ'] * df['TQQQ'].pct_change()) + \
                     (df['W_QQQ'] * df['QQQ'].pct_change()) + \
                     (df['W_GLD'] * df['GLD'].pct_change())
    
    df['Cum_Ret'] = (1 + df['Port_Ret']).cumprod()
    df['Buy_Hold'] = (1 + df['QQQ'].pct_change()).cumprod()
    
    return df

# ==========================================
# 4. 메인 화면 (그래프 색상 개선)
# ==========================================
st.title("👑 Triple Crown Asset Allocation System")
st.markdown("### :chart_with_upwards_trend: RSI Greedy Control & Dynamic Leverage Model")
st.markdown("---")

st.sidebar.header("⚙️ 시뮬레이션 설정")
st.sidebar.info("💡 **산업경영공학 졸업작품**\n데이터 기반 동적 자산배분 및 ISA 세금 최적화 시스템")

start_date = st.sidebar.date_input("시작일", datetime(2025, 1, 2))
end_date = st.sidebar.date_input("종료일", datetime(2025, 12, 31))
initial_money = st.sidebar.number_input("투자 원금 (원)", value=20000000, step=1000000)

if st.sidebar.button("🚀 시뮬레이션 실행 (Run)"):
    with st.spinner('데이터 분석 및 알고리즘 연산 중...'):
        raw_df = load_data(start_date, end_date)
        if raw_df.empty:
            st.error("데이터를 불러오지 못했습니다.")
        else:
            calc_df = add_indicators(raw_df)
            mask = (calc_df.index >= pd.to_datetime(start_date)) & (calc_df.index <= pd.to_datetime(end_date))
            sim_df = calc_df.loc[mask]
            
            if sim_df.empty:
                st.error("선택한 기간의 데이터가 부족합니다.")
            else:
                result_df = run_strategy(sim_df)
                
                final_yield = (result_df['Cum_Ret'].iloc[-1] - 1) * 100
                market_yield = (result_df['Buy_Hold'].iloc[-1] - 1) * 100
                gross_profit = initial_money * (final_yield / 100)
                
                taxable_isa = max(0, gross_profit - 4000000)
                tax_isa = taxable_isa * 0.099
                net_profit_isa = gross_profit - tax_isa
                
                taxable_normal = max(0, gross_profit - 2500000)
                tax_normal = taxable_normal * 0.22
                
                rolling_max = result_df['Cum_Ret'].cummax()
                mdd = ((result_df['Cum_Ret'] - rolling_max) / rolling_max).min() * 100

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("최종 수익률", f"{final_yield:.2f}%", f"{final_yield - market_yield:.2f}%p (vs Market)")
                col2.metric("MDD (안정성)", f"{mdd:.2f}%", "방어력 우수")
                col3.metric("ISA 실수령액", f"{int(initial_money + net_profit_isa):,}원", f"+{int(net_profit_isa):,}원")
                col4.metric("절세 효과", f"{int(tax_normal - tax_isa):,}원", "치킨 60마리 Save")
                
                st.markdown("---")
                
                tab1, tab2, tab3 = st.tabs(["📈 시뮬레이션 차트", "🧠 알고리즘 분석 (Sensors)", "📋 매매 일지"])
                
                with tab1:
                    st.subheader("Asset Growth & Regime Switching")
                    fig = go.Figure()
                    
                    # [Color Tunning 1] 내 전략: 'firebrick' (진한 빨강), 두께 2.5
                    fig.add_trace(go.Scatter(
                        x=result_df.index, y=result_df['Cum_Ret'], 
                        mode='lines', name='Triple Crown Algo', 
                        line=dict(color='firebrick', width=2.5)
                    ))
                    
                    # [Color Tunning 2] 시장: 'darkslategray' (진한 회색), 실선, 두께 1.5
                    fig.add_trace(go.Scatter(
                        x=result_df.index, y=result_df['Buy_Hold'], 
                        mode='lines', name='QQQ (Market)', 
                        line=dict(color='darkslategray', width=1.5)
                    ))
                    
                    # [Color Tunning 3] 배경색 조정 (TQQQ: Limegreen / Gold: Gold)
                    
                    # TQQQ 보유 (공격): 'limegreen', opacity 0.2 (더 잘 보이게)
                    fig.add_trace(go.Bar(
                        x=result_df.index, 
                        y=result_df['W_TQQQ'] * result_df['Cum_Ret'].max(),
                        name='Attack Mode (TQQQ)',
                        marker_color='limegreen',
                        opacity=0.2,
                        hoverinfo='none'
                    ))
                    
                    # Gold 보유 (방어): 'gold', opacity 0.5 (진하게 유지)
                    fig.add_trace(go.Bar(
                        x=result_df.index, 
                        y=result_df['W_GLD'] * result_df['Cum_Ret'].max(),
                        name='Defense Mode (Gold)',
                        marker_color='gold',
                        opacity=0.5,
                        hoverinfo='none'
                    ))

                    fig.update_layout(height=500, template="plotly_white", margin=dict(t=30, b=0, l=0, r=0))
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.caption("🟩 초록색(Lime): TQQQ 공격 | 🟨 노란색(Gold): Gold 방어 | ⬜ 흰색: QQQ 과열 제어 | 🟥 빨간선: 내 수익률 | ⬛ 검은선: 시장 수익률")

                with tab2:
                    st.subheader("Why did the AI make that decision? (XAI)")
                    st.markdown("""
                    본 시스템은 **3가지 센서(금리, VIX, 추세)**와 **RSI 제어기**를 통해 의사결정을 내립니다.
                    - **트리플 크라운(Triple Crown):** 3개 센서 중 2개 이상 경고 시 `Gold`로 대피
                    - **RSI 제어기:** 안전 상황에서도 RSI > 75 과열 시 `QQQ`로 감속 (TQQQ 매도)
                    """)
                    
                    display_cols = ['TNX', 'VIX', 'QQQ', 'RSI', 'Sensor_TNX', 'Sensor_VIX', 'Sensor_Trend', 'Regime']
                    
                    def highlight_danger(val):
                        color = 'red' if '위험' in str(val) or '붕괴' in str(val) else 'green'
                        return f'color: {color}; font-weight: bold'
                    
                    st.dataframe(
                        result_df[display_cols].style.applymap(highlight_danger, subset=['Sensor_TNX', 'Sensor_VIX', 'Sensor_Trend']),
                        use_container_width=True,
                        height=400
                    )
                    
                with tab3:
                    st.subheader("Trading Log")
                    log_df = result_df[['Regime', 'Port_Ret', 'Cum_Ret']].copy()
                    log_df['Daily_Profit'] = log_df['Port_Ret'].apply(lambda x: f"{x*100:.2f}%")
                    log_df['Total_Return'] = log_df['Cum_Ret'].apply(lambda x: f"{(x-1)*100:.2f}%")
                    st.dataframe(log_df.sort_index(ascending=False), use_container_width=True)

else:
    st.info("👈 왼쪽 사이드바에서 날짜를 확인하고 [시뮬레이션 실행] 버튼을 눌러주세요.")