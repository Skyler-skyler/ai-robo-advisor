import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# 設定網頁基本資訊與中文字型
st.set_page_config(page_title="AI 市場氣象台理財機器人", page_icon="🤖", layout="wide")
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK TC', 'Noto Sans CJK JP', 'Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 載入資料與快取設定
# ==========================================
@st.cache_data
def load_data():
    prices = pd.read_csv('etf_daily_prices.csv', index_col='Date', parse_dates=True)
    daily_returns = pd.read_csv('etf_daily_returns.csv', index_col='Date', parse_dates=True)
    ml_df = pd.read_csv('ml_feature_dataset.csv', parse_dates=['Month'])
    backtest_df = pd.read_pickle('backtest_results.pkl')
    return prices, daily_returns, ml_df, backtest_df

prices, daily_returns, ml_df, backtest_df = load_data()
assets = list(prices.columns)
N = len(assets)
feature_cols = ['Mom_1M', 'Mom_3M', 'Mom_6M', 'Vol_20D', 'Vol_60D', 'Bias_60D']
latest_prices = prices.iloc[-1].values  # 取得最新一個交易日收盤價

# ==========================================
# 2. Black-Litterman 即時最佳化引擎
# ==========================================
def run_live_robo_advisor(delta, max_weight, confidence_scale):
    latest_month = ml_df['Month'].max()
    train_data = ml_df[ml_df['Month'] < latest_month]
    latest_data = ml_df[ml_df['Month'] == latest_month].set_index('Asset').loc[assets]
    
    current_regime = int(latest_data['Market_Regime'].iloc[0])
    current_mkt_vol = float(latest_data['Mkt_Vol'].iloc[0])
    
    # 狀態感知隨機森林訓練
    regime_train = train_data[train_data['Market_Regime'] == current_regime]
    if len(regime_train) < 30:
        regime_train = train_data
        
    rf = RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)
    rf.fit(regime_train[feature_cols], regime_train['Next_Month_Return'])
    
    # 預測下個月報酬率作為觀點 Q
    pred_monthly = rf.predict(latest_data[feature_cols])
    Q_annual = pred_monthly * 12.0
    
    # 計算觀點不確定性矩陣 Omega
    mse_monthly = np.mean((regime_train['Next_Month_Return'] - rf.predict(regime_train[feature_cols])) ** 2)
    base_mult = 1.5 if current_regime == 1 else 0.8
    omega_val = (mse_monthly * 12.0) * base_mult / confidence_scale
    Omega = np.eye(N) * max(omega_val, 1e-4)
    
    # 市場基準權重與共變異數矩陣
    asset_order_map = {
        '台股大盤(006208)': 0.20, '台股低波(00713)': 0.10, '美股大盤(00646)': 0.25,
        '美債20年(00679B)': 0.20, '投資級債(00720B)': 0.15, '黃金ETF(00635U)': 0.10
    }
    w_mkt = np.array([asset_order_map[a] for a in assets])
    Sigma = daily_returns.tail(252).cov().values * 252.0
    
    # BL 貝氏更新
    tau = 0.05
    pi = delta * Sigma @ w_mkt
    P = np.eye(N)
    tau_Sigma_inv = np.linalg.inv(tau * Sigma)
    Omega_inv = np.linalg.inv(Omega)
    mu_BL = np.linalg.inv(tau_Sigma_inv + P.T @ Omega_inv @ P) @ (tau_Sigma_inv @ pi + P.T @ Omega_inv @ Q_annual)
    
    # 效用最大化求解
    def obj(w):
        return -(w @ mu_BL - 0.5 * delta * (w @ Sigma @ w))
    
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    bounds = tuple((0.0, max_weight) for _ in range(N))
    res = minimize(obj, w_mkt, method='SLSQP', bounds=bounds, constraints=cons)
    w_opt = res.x if res.success else w_mkt
    
    # 計算風險貢獻度 (Risk Contribution)
    port_vol = np.sqrt(w_opt @ Sigma @ w_opt)
    port_ret = w_opt @ mu_BL
    marginal_risk = (Sigma @ w_opt) / port_vol
    risk_contrib = (w_opt * marginal_risk) / port_vol
    
    return {
        'latest_month': latest_month,
        'regime': current_regime,
        'mkt_vol': current_mkt_vol,
        'w_opt': w_opt,
        'w_mkt': w_mkt,
        'mu_BL': mu_BL,
        'port_ret': port_ret,
        'port_vol': port_vol,
        'risk_contrib': risk_contrib,
        'Sigma': Sigma
    }

# ==========================================
# 3. 側邊欄：投資人風險屬性問卷 (KYC)
# ==========================================
st.sidebar.header("📋 投資人風險屬性評估 (KYC)")
invest_amount = st.sidebar.number_input("預計投資總金額 (新台幣 元)", min_value=10000, max_value=100000000, value=300000, step=10000)

q1 = st.sidebar.selectbox("1. 您的投資目標與預計持有期間？", [
    "1年內短期資金停泊 (1分)",
    "1~3年中期理財規劃 (2分)",
    "3~5年穩健資產累積 (3分)",
    "5年以上長期退休/財富增長 (4分)"
], index=2)

q2 = st.sidebar.selectbox("2. 若投資組合在一個月內下跌 15%，您的反應是？", [
    "非常焦慮，立刻全部賣出停損 (1分)",
    "感到不安，考慮減碼部分高風險資產 (2分)",
    "保持冷靜，按原定計畫繼續持有 (3分)",
    "視為加碼良機，願意逢低買進 (4分)"
], index=2)

q3 = st.sidebar.selectbox("3. 您對投資經驗與金融商品的熟悉程度？", [
    "完全沒有經驗，僅使用過定存 (1分)",
    "買過儲蓄險或少量基金/ETF (2分)",
    "有台股或美股 ETF 投資經驗 (3分)",
    "熟悉資產配置與市場波動特性 (4分)"
], index=2)

score = int(q1[-3]) + int(q2[-3]) + int(q3[-3])

if score <= 5:
    profile_name = "🛡️ 保守防禦型 (Conservative)"
    delta_val = 4.5
elif score <= 9:
    profile_name = "⚖️ 穩健平衡型 (Moderate)"
    delta_val = 2.5
else:
    profile_name = "🚀 積極成長型 (Aggressive)"
    delta_val = 1.2

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ 進階模型參數微調")
max_w = st.sidebar.slider("單一資產配置上限 (避免過度集中)", 0.25, 0.60, 0.40, 0.05)
conf_scale = st.sidebar.slider("AI 預測觀點採信權重 (信心旋鈕)", 0.5, 2.0, 1.0, 0.1)

# 執行即時計算
result = run_live_robo_advisor(delta=delta_val, max_weight=max_w, confidence_scale=conf_scale)

# ==========================================
# 4. 主畫面呈現
# ==========================================
st.title("🤖 AI 市場氣象台 × Black-Litterman 智慧理財機器人")
st.markdown("結合 **機器學習市場狀態偵測 (Regime Detection)**、**貝氏投資組合最佳化** 與 **台股實戰交易執行系統**。")

# 頂部關鍵儀表板
col1, col2, col3, col4 = st.columns(4)
col1.metric("您的投資人屬性", profile_name, f"KYC 總分: {score}/12")
regime_label = "⛈️ 高波動警戒期 (防禦模式)" if result['regime'] == 1 else "☀️ 低波動平穩期 (成長模式)"
col2.metric("AI 偵測當前市場狀態", regime_label, f"大盤波動率: {result['mkt_vol']*100:.1f}%")
col3.metric("組合預期年化報酬", f"{result['port_ret']*100:.2f}%", "BL 後驗預期報酬")
col4.metric("組合預期年化波動", f"{result['port_vol']*100:.2f}%", f"夏普值預估: {(result['port_ret']-0.015)/result['port_vol']:.2f}")

st.markdown("---")

# 四大功能分頁
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 專屬資產配置分析",
    "🛒 台股零股實戰下單清單 & 再平衡警示",
    "⚖️ 資金佔比 vs. 風險預算體檢",
    "📈 歷史回測與 AI 決策透明度"
])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("💡 AI 建議投資組合權重")
        alloc_df = pd.DataFrame({
            '資產標的': assets,
            '市場基準權重 (%)': result['w_mkt'] * 100,
            'AI 建議權重 (%)': result['w_opt'] * 100,
            '建議配置金額 (元)': np.round(result['w_opt'] * invest_amount, 0),
            'AI 預期年化報酬 (%)': result['mu_BL'] * 100
        })
        st.dataframe(alloc_df.style.format({
            '市場基準權重 (%)': '{:.1f}%',
            'AI 建議權重 (%)': '{:.1f}%',
            '建議配置金額 (元)': '{:,.0f}',
            'AI 預期年化報酬 (%)': '{:.2f}%'
        }), use_container_width=True)
        
        st.info(f"**診斷解說**：目前系統判定市場處於 **{regime_label}**，並針對您 **{profile_name}** 的風險承受度（風險趨避係數 $\\delta={delta_val}$），自動平衡預期報酬與波動風險。")

    with c2:
        st.subheader("🥧 資金配置圓餅圖")
        fig1, ax1 = plt.subplots(figsize=(6, 4.5))
        mask = result['w_opt'] > 0.005
        ax1.pie(result['w_opt'][mask], labels=np.array(assets)[mask], autopct='%1.1f%%', startangle=140, colors=plt.cm.Set2.colors)
        ax1.set_title("AI 最適資金配置比例")
        st.pyplot(fig1)

with tab2:
    st.subheader("🛒 台股零股實戰下單清單 (盤中/盤後零股交易試算)")
    st.markdown(f"依據最新交易日（**{prices.index[-1].date()}**）收盤價與您的投資預算 **{invest_amount:,.0f} 元**，自動換算可執行買進股數（無條件捨去至整數股，預留零頭為現金緩衝）：")
    
    target_amounts = result['w_opt'] * invest_amount
    shares_to_buy = np.floor(target_amounts / latest_prices).astype(int)
    actual_cost = shares_to_buy * latest_prices
    est_fee = np.maximum(np.floor(actual_cost * 0.001425 * 0.28), 1)
    est_fee = np.where(shares_to_buy == 0, 0, est_fee)
    
    order_df = pd.DataFrame({
        '資產標的': assets,
        '最新收盤價 (元)': latest_prices,
        'AI 目標權重 (%)': result['w_opt'] * 100,
        '建議買進股數 (股)': shares_to_buy,
        '預估成交金額 (元)': actual_cost,
        '預估手續費 (28折/元)': est_fee,
        '實際佔比 (%)': (actual_cost / invest_amount) * 100
    })
    
    st.dataframe(order_df.style.format({
        '最新收盤價 (元)': '{:.2f}',
        'AI 目標權重 (%)': '{:.1f}%',
        '建議買進股數 (股)': '{:,d}',
        '預估成交金額 (元)': '{:,.0f}',
        '預估手續費 (28折/元)': '{:,.0f}',
        '實際佔比 (%)': '{:.1f}%'
    }), use_container_width=True)
    
    total_spent = np.sum(actual_cost) + np.sum(est_fee)
    cash_left = invest_amount - total_spent
    
    m1, m2, m3 = st.columns(3)
    m1.metric("實際投入股票/ETF總金額", f"{np.sum(actual_cost):,.0f} 元", f"資金利用率: {(np.sum(actual_cost)/invest_amount)*100:.1f}%")
    m2.metric("預估券商交易手續費", f"{np.sum(est_fee):,.0f} 元", "以台股零股電子下單 28 折估算")
    m3.metric("帳戶剩餘現金緩衝", f"{cash_left:,.0f} 元", "保留作下次再平衡預備金")
    
    st.markdown("---")
    st.subheader("🔔 定期再平衡警示系統 (Threshold Rebalancing Monitor)")
    st.markdown("為避免頻繁換手被手續費吃掉獲利，本系統採用 **「5% 偏離容忍區間 (Tolerance Band)」**。您可以輸入目前手中已持有的各檔市值，檢查是否觸發再平衡警報：")
    
    drift_threshold = st.slider("設定再平衡觸發門檻 (單一資產權重偏離超過此 % 數即發出警報)", 2.0, 10.0, 5.0, 0.5)
    
    st.caption("👇 下方預設模擬「台股大漲、美債下跌導致持倉權重失衡」的常見情境，您也可以直接修改數字測試：")
    cols_hold = st.columns(N)
    current_holdings = []
    default_sim_weights = np.clip(result['w_opt'] + np.array([0.08, 0.02, 0.03, -0.07, -0.04, -0.02]), 0, 1)
    default_sim_weights = default_sim_weights / np.sum(default_sim_weights)
    
    for idx, asset in enumerate(assets):
        with cols_hold[idx]:
            val = st.number_input(f"{asset[:4]} 現值", min_value=0, value=int(round(default_sim_weights[idx] * invest_amount, -2)), step=1000, key=f"hold_{idx}")
            current_holdings.append(val)
            
    current_holdings = np.array(current_holdings)
    total_hold = np.sum(current_holdings)
    
    if total_hold > 0:
        curr_w = current_holdings / total_hold
        drift = (curr_w - result['w_opt']) * 100
        action_shares = np.round(((result['w_opt'] * total_hold) - current_holdings) / latest_prices).astype(int)
        
        status_list = []
        for d in drift:
            if d > drift_threshold:
                status_list.append("🚨 超標偏高 (建議賣出減碼)")
            elif d < -drift_threshold:
                status_list.append("⚠️ 嚴重低配 (建議買進加碼)")
            else:
                status_list.append("✅ 正常區間 (無需動作)")
                
        rebal_df = pd.DataFrame({
            '資產標的': assets,
            '目前持倉權重 (%)': curr_w * 100,
            'AI 目標權重 (%)': result['w_opt'] * 100,
            '權重偏離幅度 (%)': drift,
            '系統診斷狀態': status_list,
            '再平衡調整股數': action_shares
        })
        
        st.dataframe(rebal_df.style.format({
            '目前持倉權重 (%)': '{:.1f}%',
            'AI 目標權重 (%)': '{:.1f}%',
            '權重偏離幅度 (%)': '{:+.1f}%',
            '再平衡調整股數': '{:+d} 股'
        }), use_container_width=True)
        
        if np.any(np.abs(drift) > drift_threshold):
            st.error("🚨 **再平衡警報觸發！** 您的投資組合已有資產偏離目標權重超過容忍門檻，風險暴露已不符合您的 KYC 屬性，建議依照上表「再平衡調整股數」執行高賣低買！")
        else:
            st.success("✅ **投資組合健康良好！** 所有資產權重皆在容忍區間內，本月無需交易，省下不必要的手續費與證交稅。")

with tab3:
    st.subheader("🔍 打破迷思：你的錢放哪裡 vs. 你的風險從哪來？")
    st.markdown("根據 **Risk Budgeting（風險預算理論）**，高波動資產即使只佔 40% 資金，往往卻貢獻了超過 70% 的整體風險。下圖檢視您的組合是否達到真正的風險分散：")
    
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    x = np.arange(N)
    width = 0.35
    ax2.bar(x - width/2, result['w_opt'] * 100, width, label='資金配置佔比 (%)', color='#3b82f6')
    ax2.bar(x + width/2, result['risk_contrib'] * 100, width, label='實際風險貢獻度 (%)', color='#f97316')
    ax2.set_xticks(x)
    ax2.set_xticklabels(assets, rotation=15)
    ax2.set_ylabel('百分比 (%)')
    ax2.set_title('資金權重 vs. 風險貢獻度對比圖')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    st.pyplot(fig2)

with tab4:
    st.subheader("📜 歷史樣本外回測績效與 AI 特徵可解釋性")
    col_a, col_b = st.columns(2)
    with col_a:
        st.image('chart1_cumulative_return.png', caption='樣本外回測累積淨值走勢 (扣交易成本)')
    with col_b:
        st.image('chart2_dynamic_weights.png', caption='歷史動態權重演變 (隨市場狀態自動防禦)')
    st.image('chart3_feature_importance.png', caption='隨機森林模型特徵重要性分析', width=650)
