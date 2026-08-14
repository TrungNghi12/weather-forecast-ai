import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import hashlib
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="WeatherIQ — Cà Mau",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global style ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Layout & background ── */
.main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebar"] .stDivider { border-color: #334155; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] { background: #1e293b; border-radius: 12px; }

/* ── Page header ── */
.page-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1d3461 50%, #1e40af 100%);
    border-radius: 20px;
    padding: 36px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.page-hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(circle at 80% 50%, rgba(59,130,246,0.25) 0%, transparent 60%);
}
.page-hero h1 {
    font-size: 2.2rem; font-weight: 700;
    color: #f8fafc; margin: 0 0 6px 0;
    position: relative;
}
.page-hero p {
    font-size: 0.95rem; color: #94a3b8;
    margin: 0; position: relative;
}
.page-hero .badge {
    display: inline-block;
    background: rgba(59,130,246,0.25);
    border: 1px solid rgba(59,130,246,0.5);
    color: #93c5fd !important;
    border-radius: 20px; padding: 3px 14px;
    font-size: 0.72rem; font-weight: 600;
    letter-spacing: 1.2px; text-transform: uppercase;
    margin-bottom: 12px;
}

/* ── KPI cards ── */
.kpi-grid { display: grid; gap: 14px; margin-bottom: 24px; }
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 20px 22px;
    transition: box-shadow 0.2s, transform 0.2s;
    position: relative; overflow: hidden;
}
.kpi-card::after {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    border-radius: 16px 16px 0 0;
}
.kpi-card.blue::after  { background: #3b82f6; }
.kpi-card.red::after   { background: #ef4444; }
.kpi-card.green::after { background: #10b981; }
.kpi-card.purple::after{ background: #8b5cf6; }
.kpi-card:hover { box-shadow: 0 8px 24px rgba(0,0,0,0.08); transform: translateY(-2px); }
.kpi-value {
    font-size: 2rem; font-weight: 700;
    font-family: 'DM Mono', monospace; line-height: 1;
    margin-bottom: 6px;
}
.kpi-label { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px; }
.kpi-delta { font-size: 0.78rem; color: #94a3b8; margin-top: 4px; }

/* ── Section headers ── */
.section-title {
    font-size: 1.05rem; font-weight: 600; color: #0f172a;
    margin: 28px 0 14px 0;
    display: flex; align-items: center; gap: 8px;
}
.section-title::after {
    content: ''; flex: 1; height: 1px; background: #e2e8f0;
}

/* ── Model metrics strip ── */
.metrics-strip {
    display: flex; gap: 12px;
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 20px;
    align-items: center;
    flex-wrap: wrap;
}
.metrics-strip .ms-item { font-size: 0.9rem; }
.metrics-strip .ms-val { font-family: 'DM Mono', monospace; font-weight: 600; color: #0369a1; }
.metrics-strip .ms-lbl { color: #64748b; font-size: 0.78rem; }
.metrics-strip .ms-divider { width: 1px; height: 30px; background: #bae6fd; }

/* ── Predict result box ── */
.predict-result {
    background: linear-gradient(135deg, #0f172a, #1e3a8a);
    border-radius: 20px;
    padding: 40px;
    text-align: center;
    margin-top: 24px;
    position: relative; overflow: hidden;
}
.predict-result::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(circle at 50% 0%, rgba(59,130,246,0.3) 0%, transparent 70%);
}
.predict-result .pr-label {
    font-size: 0.72rem; letter-spacing: 2px; text-transform: uppercase;
    color: #93c5fd; margin-bottom: 12px; position: relative;
}
.predict-result .pr-value {
    font-size: 4.5rem; font-weight: 700; font-family: 'DM Mono', monospace;
    color: #fbbf24; line-height: 1; position: relative;
    text-shadow: 0 0 40px rgba(251,191,36,0.4);
}
.predict-result .pr-note {
    font-size: 0.85rem; color: #64748b; margin-top: 14px; position: relative;
}

/* ── Chat ── */
.chat-bubble-bot {
    background: #f1f5f9;
    color: #000000 !important;   /* ép màu đen */
    border-radius: 16px 16px 16px 4px;
    padding: 10px 14px;
    font-size: 0.9rem;
    margin: 6px 0;
    max-width: 90%;
    opacity: 1 !important;       /* tránh bị mờ */
}
.chat-bubble-bot {
    background: #f1f5f9; color: #0f172a;
    border-radius: 16px 16px 16px 4px;
    padding: 10px 14px; font-size: 0.88rem;
    margin: 6px 0; max-width: 90%;
}

/* ── Sidebar brand ── */
.sidebar-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 0 16px 0;
}
.sidebar-brand .brand-icon { font-size: 2rem; }
.sidebar-brand .brand-name { font-size: 1.25rem; font-weight: 700; color: #f8fafc; }
.sidebar-brand .brand-sub  { font-size: 0.72rem; color: #64748b; letter-spacing: 1px; }

.model-badge {
    background: rgba(16,185,129,0.15);
    border: 1px solid rgba(16,185,129,0.4);
    border-radius: 8px; padding: 8px 12px;
    font-size: 0.82rem; color: #6ee7b7 !important;
}
.model-badge-err {
    background: rgba(239,68,68,0.15);
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 8px; padding: 8px 12px;
    font-size: 0.82rem; color: #fca5a5 !important;
}

/* ── Tag chips ── */
.chip {
    display: inline-block;
    background: rgba(59,130,246,0.12);
    border: 1px solid rgba(59,130,246,0.3);
    color: #3b82f6 !important; border-radius: 20px;
    padding: 2px 10px; font-size: 0.72rem; font-weight: 600;
    margin: 2px; letter-spacing: 0.5px;
}

/* ── Data quality table ── */
.quality-ok   { color: #10b981; font-weight: 600; }
.quality-warn { color: #f59e0b; font-weight: 600; }
.quality-bad  { color: #ef4444; font-weight: 600; }

/* ── Tabs override ── */
[data-testid="stTabs"] [role="tab"] {
    font-size: 0.88rem; font-weight: 500; padding: 8px 18px;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: #1e40af; border-bottom-color: #1e40af;
}
</style>
""", unsafe_allow_html=True)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.35,
    "grid.linestyle": "--", "grid.linewidth": 0.6,
})

C_BLUE   = "#3b82f6"
C_RED    = "#ef4444"
C_GREEN  = "#10b981"
C_PURPLE = "#8b5cf6"
C_AMBER  = "#f59e0b"
C_BG     = "#f8fafc"
C_TEXT   = "#0f172a"

MODEL_FEATURES = ['tempmax', 'tempmin', 'dew', 'humidity', 'cloudcover', 'tempmax_roll7']
MODEL_FILE_PATHS = [
    os.path.join("models", "linear_regression_model.pkl"),
    "linear_regression_model.pkl",
]
MODEL_FILE = os.path.join("models", "linear_regression_model.pkl")

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("df", None), ("messages", []), ("model", None),
    ("model_metrics", None), ("df_feat", None), ("file_hash", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Model loader (cached) ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    for p in MODEL_FILE_PATHS:
        if os.path.exists(p):
            return joblib.load(p)
    return None

st.session_state.model = load_model()

def models_ready():
    return st.session_state.model is not None

# ── Data helpers ──────────────────────────────────────────────────────────────
def file_hash(uploaded_file):
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()

@st.cache_data(show_spinner=False)
def preprocess_cached(csv_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')
    df = df.sort_values('datetime').reset_index(drop=True)
    keep_cols = ['datetime','tempmax','tempmin','temp','feelslikemax','feelslikemin',
                 'feelslike','dew','humidity','precip','precipprob','windspeed','windgust',
                 'sealevelpressure','cloudcover','solarradiation','solarenergy','uvindex',
                 'sunrise','sunset']
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()
    temp_cols = [c for c in ['tempmax','tempmin','temp','dew','humidity','sealevelpressure',
                              'feelslikemax','feelslikemin','feelslike'] if c in df.columns]
    df[temp_cols] = df[temp_cols].interpolate(method='linear')
    fill_zero = [c for c in ['precip','precipprob','windgust','cloudcover'] if c in df.columns]
    df[fill_zero] = df[fill_zero].fillna(0)
    return df

@st.cache_data(show_spinner=False)
def build_features_cached(csv_bytes: bytes) -> pd.DataFrame:
    df = preprocess_cached(csv_bytes)
    df = df.copy()
    df['tempmax_roll7'] = df['tempmax'].rolling(7).mean()
    df['target'] = df['tempmax'].shift(-1)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

@st.cache_data(show_spinner=False)
def compute_metrics_cached(csv_bytes: bytes, _model) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    df_feat = build_features_cached(csv_bytes)
    X = df_feat[MODEL_FEATURES]
    y = df_feat['target']
    split = int(len(df_feat) * 0.80)
    X_test, y_test = X.iloc[split:], y.iloc[split:]
    preds = _model.predict(X_test)
    return {
        'R2':      round(r2_score(y_test, preds), 4),
        'MAE':     round(mean_absolute_error(y_test, preds), 3),
        'RMSE':    round(np.sqrt(mean_squared_error(y_test, preds)), 3),
        'preds':   preds,
        'actuals': y_test.values,
        'n_train': split,
        'n_test':  len(y_test),
    }

def predict_tomorrow(row_dict):
    X = pd.DataFrame([row_dict])[MODEL_FEATURES]
    return round(float(st.session_state.model.predict(X)[0]), 2)

def auto_insights(df: pd.DataFrame) -> list[str]:
    insights = []
    if "temp" in df.columns:
        avg_t = df["temp"].mean()
        max_t, min_t = df["temp"].max(), df["temp"].min()
        std_t = df["temp"].std()
        insights.append(f"🌡️ Nhiệt độ dao động **{min_t:.1f}° – {max_t:.1f}°**, trung bình **{avg_t:.1f}°** (độ lệch chuẩn: {std_t:.1f}°).")
        hot = (df["temp"] > avg_t + std_t).sum()
        insights.append(f"☀️ **{hot} ngày** ({hot/len(df)*100:.0f}%) có nhiệt độ bất thường cao (> TB + 1σ).")
    if "humidity" in df.columns:
        avg_h = df["humidity"].mean()
        insights.append(f"💧 Độ ẩm trung bình **{avg_h:.1f}%** — {'🔵 ẩm cao' if avg_h > 70 else '🟡 vừa phải'}.")
    if "tempmax" in df.columns:
        insights.append(f"🔆 Tempmax: TB **{df['tempmax'].mean():.1f}°**, cao nhất **{df['tempmax'].max():.1f}°**, thấp nhất **{df['tempmax'].min():.1f}°**.")
    if "precip" in df.columns:
        rainy = (df["precip"] > 0).sum()
        heavy = (df["precip"] > 10).sum() if "precip" in df.columns else 0
        insights.append(f"🌧️ **{rainy} ngày có mưa** ({rainy/len(df)*100:.0f}%), trong đó **{heavy} ngày mưa lớn** (>10mm).")
    if "windspeed" in df.columns:
        avg_w = df["windspeed"].mean()
        max_w = df["windspeed"].max()
        insights.append(f"💨 Gió trung bình **{avg_w:.1f} km/h**, gió mạnh nhất **{max_w:.1f} km/h**.")
    return insights

# ── Figure factory ────────────────────────────────────────────────────────────
def make_fig(w=10, h=4, ncols=1):
    if ncols == 1:
        fig, ax = plt.subplots(figsize=(w, h))
        fig.patch.set_facecolor("white")
        ax.set_facecolor(C_BG)
        ax.tick_params(colors=C_TEXT, labelsize=8)
        ax.title.set_color(C_TEXT)
        ax.xaxis.label.set_color(C_TEXT)
        ax.yaxis.label.set_color(C_TEXT)
        return fig, ax
    fig, axes = plt.subplots(1, ncols, figsize=(w, h))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor(C_BG)
        ax.tick_params(colors=C_TEXT, labelsize=8)
        ax.title.set_color(C_TEXT)
    return fig, axes

# ── Chatbot logic (rule-based, upgraded) ──────────────────────────────────────
def chatbot_reply(prompt: str, df_ctx, metrics) -> str:
    p = prompt.lower().strip()

    # ── Greetings ──
    if any(w in p for w in ["hello","hi","chào","xin chào","hey","alo"]):
        return (
            "👋 Xin chào! Tôi là **WeatherIQ Bot** — trợ lý phân tích thời tiết Cà Mau.\n\n"
            "**Tôi có thể giúp bạn:**\n"
            "- 🌡️ Phân tích nhiệt độ, độ ẩm, gió, mưa\n"
            "- 🤖 Xem kết quả đánh giá model (R², MAE, RMSE)\n"
            "- 💡 Tóm tắt insights từ dữ liệu\n"
            "- 🎯 Hướng dẫn sử dụng tab Dự đoán\n"
            "- 📅 So sánh nhiệt độ theo mùa / tháng"
        )

    # ── Help ──
    if any(w in p for w in ["help","giúp","hướng dẫn","hỗ trợ","làm gì","tính năng"]):
        return (
            "🛠️ **Các câu hỏi tôi có thể trả lời:**\n\n"
            "| Chủ đề | Ví dụ câu hỏi |\n"
            "|--------|---------------|\n"
            "| Nhiệt độ | *nhiệt độ cao nhất là bao nhiêu?* |\n"
            "| Độ ẩm | *độ ẩm trung bình?* |\n"
            "| Mưa | *bao nhiêu ngày có mưa?* |\n"
            "| Gió | *tốc độ gió mạnh nhất?* |\n"
            "| Model | *r2 là bao nhiêu? / model chính xác không?* |\n"
            "| Insights | *nhận xét dữ liệu / tóm tắt* |\n"
            "| Dự đoán | *dự đoán ngày mai* |\n"
            "| Dữ liệu | *dữ liệu có bao nhiêu dòng?* |"
        )

    # ── Model metrics ──
    if any(w in p for w in ["model","r2","mae","rmse","độ chính xác","sai số","linear","regression","đánh giá"]):
        if not models_ready():
            return "❌ Model chưa được tải. Kiểm tra file `linear_regression_model.pkl`."
        if metrics is None:
            return "⚠️ Chưa tính được metrics. Vui lòng upload CSV trước!"
        r2, mae, rmse = metrics['R2'], metrics['MAE'], metrics['RMSE']
        quality = "🟢 Tốt" if r2 > 0.9 else ("🟡 Khá" if r2 > 0.75 else "🔴 Cần cải thiện")
        return (
            f"🤖 **Đánh giá Model — Linear Regression**\n\n"
            f"| Chỉ số | Giá trị | Nhận xét |\n"
            f"|--------|---------|----------|\n"
            f"| R² | **{r2}** | {quality} |\n"
            f"| MAE | **{mae}°C** | Sai số TB |\n"
            f"| RMSE | **{rmse}°C** | Sai số bình phương |\n\n"
            f"Train: **{metrics['n_train']} ngày** | Test: **{metrics['n_test']} ngày**"
        )

    # ── Dự đoán ──
    if any(w in p for w in ["dự đoán","ngày mai","predict","forecast"]):
        return "🎯 Vào tab **🎯 Dự đoán** → nhập các thông số hôm nay → nhấn **Dự đoán**!\n\nModel sẽ cho bạn biết tempmax ngày mai kèm sai số ± MAE."

    if df_ctx is None:
        if any(w in p for w in ["nhiệt","temp","ẩm","mưa","gió","insight","data","dữ liệu"]):
            return "⚠️ Bạn chưa upload CSV. Hãy upload file dữ liệu thời tiết ở sidebar nhé!"
        return "Hãy hỏi tôi về: **nhiệt độ, độ ẩm, mưa, gió, model, insights** hoặc **dự đoán** 😊"

    # ── Data stats ──
    if any(w in p for w in ["dữ liệu","data","bao nhiêu dòng","cột","rows","thông tin","tổng quan"]):
        date_range = ""
        if "datetime" in df_ctx.columns:
            date_range = f"\n- 📅 Thời gian: **{df_ctx['datetime'].min().date()}** → **{df_ctx['datetime'].max().date()}**"
        return (
            f"📊 **Tổng quan dữ liệu**\n\n"
            f"- Số ngày: **{len(df_ctx):,}**\n"
            f"- Số cột: **{len(df_ctx.columns)}**{date_range}\n"
            f"- Cột chính: {', '.join([c for c in df_ctx.columns if c != 'datetime'][:8])}"
        )

    # ── Temperature ──
    if any(w in p for w in ["nhiệt","temp","nóng","lạnh","độ c","°"]):
        parts = []
        for col, label in [("tempmax","Tempmax"), ("tempmin","Tempmin"), ("temp","Nhiệt TB")]:
            if col in df_ctx.columns:
                s = df_ctx[col]
                parts.append(f"| {label} | **{s.mean():.1f}°** | {s.min():.1f}° | {s.max():.1f}° |")
        if parts:
            return (
                "🌡️ **Thống kê nhiệt độ**\n\n"
                "| Loại | Trung bình | Thấp nhất | Cao nhất |\n"
                "|------|-----------|-----------|----------|\n"
                + "\n".join(parts)
            )
        return "Không tìm thấy cột nhiệt độ trong dữ liệu."

    # ── Humidity ──
    if any(w in p for w in ["độ ẩm","ẩm","humidity"]):
        if "humidity" in df_ctx.columns:
            h = df_ctx["humidity"]
            high = (h > 80).sum()
            return (
                f"💧 **Độ ẩm**\n\n"
                f"- Trung bình: **{h.mean():.1f}%** | Min: {h.min():.0f}% | Max: {h.max():.0f}%\n"
                f"- Ngày độ ẩm cao (>80%): **{high} ngày** ({high/len(df_ctx)*100:.0f}%)"
            )
        return "Không có cột độ ẩm trong dữ liệu."

    # ── Rain ──
    if any(w in p for w in ["mưa","rain","precip","lượng mưa"]):
        if "precip" in df_ctx.columns:
            p_col = df_ctx["precip"]
            rainy = (p_col > 0).sum()
            heavy = (p_col > 10).sum()
            total = p_col.sum()
            return (
                f"🌧️ **Lượng mưa**\n\n"
                f"- Số ngày có mưa: **{rainy}** ({rainy/len(df_ctx)*100:.0f}%)\n"
                f"- Ngày mưa lớn (>10mm): **{heavy}**\n"
                f"- Tổng lượng mưa: **{total:.0f} mm**\n"
                f"- Trung bình/ngày có mưa: **{p_col[p_col>0].mean():.1f} mm**"
            )
        return "Không có dữ liệu lượng mưa."

    # ── Wind ──
    if any(w in p for w in ["gió","wind","windspeed","windgust"]):
        parts = []
        if "windspeed" in df_ctx.columns:
            w = df_ctx["windspeed"]
            parts.append(f"- Tốc độ gió TB: **{w.mean():.1f} km/h** | Max: **{w.max():.1f} km/h**")
        if "windgust" in df_ctx.columns:
            wg = df_ctx["windgust"]
            parts.append(f"- Gió giật max: **{wg.max():.1f} km/h**")
        return "💨 **Gió**\n\n" + "\n".join(parts) if parts else "Không có dữ liệu gió."

    # ── Cloudcover / UV ──
    if any(w in p for w in ["mây","cloud","cloudcover"]):
        if "cloudcover" in df_ctx.columns:
            c = df_ctx["cloudcover"]
            clear = (c < 20).sum()
            return f"☁️ Mây che phủ TB: **{c.mean():.1f}%** | Ngày ít mây (<20%): **{clear}**"

    if any(w in p for w in ["uv","tia cực tím","nắng"]):
        if "uvindex" in df_ctx.columns:
            u = df_ctx["uvindex"]
            high = (u >= 8).sum()
            return f"☀️ UV Index TB: **{u.mean():.1f}** | Ngày UV cao (≥8): **{high}** ngày"

    # ── Seasonal / monthly ──
    if any(w in p for w in ["tháng","mùa","season","month","theo tháng"]):
        if "datetime" in df_ctx.columns and "tempmax" in df_ctx.columns:
            df_ctx["_month"] = df_ctx["datetime"].dt.month
            monthly = df_ctx.groupby("_month")["tempmax"].mean()
            hottest = monthly.idxmax()
            coolest = monthly.idxmin()
            return (
                f"📅 **Nhiệt độ theo tháng**\n\n"
                f"- Tháng nóng nhất: **Tháng {hottest}** ({monthly[hottest]:.1f}°)\n"
                f"- Tháng mát nhất: **Tháng {coolest}** ({monthly[coolest]:.1f}°)\n\n"
                "Xem biểu đồ chi tiết tại tab **🔬 Phân tích sâu**."
            )

    # ── Insights / summary ──
    if any(w in p for w in ["insight","nhận xét","tóm tắt","phân tích","summary","tổng hợp"]):
        lines = auto_insights(df_ctx)
        return "🔍 **Nhận xét tự động**\n\n" + "\n\n".join(lines)

    # ── Missing / quality ──
    if any(w in p for w in ["thiếu","null","missing","nan","chất lượng"]):
        missing = df_ctx.isnull().sum()
        cols_miss = missing[missing > 0]
        if len(cols_miss) == 0:
            return "✅ Dữ liệu đầy đủ, không có giá trị thiếu!"
        rows = "\n".join([f"- {c}: **{v}** giá trị thiếu ({v/len(df_ctx)*100:.1f}%)" for c, v in cols_miss.items()])
        return f"⚠️ **Giá trị thiếu**\n\n{rows}"

    # ── Fallback ──
    return (
        "🤔 Tôi chưa hiểu câu hỏi của bạn. Hãy thử hỏi về:\n"
        "**nhiệt độ · độ ẩm · mưa · gió · mây · model · insights · dữ liệu · dự đoán**"
    )

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class='sidebar-brand'>
        <span class='brand-icon'>🌤️</span>
        <div>
            <div class='brand-name'>WeatherIQ</div>
            <div class='brand-sub'>CÀ MAU · WEATHER ANALYTICS</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Model status
    if models_ready():
        st.markdown(f"<div class='model-badge'>✅ &nbsp;<b>Linear Regression</b> — Sẵn sàng<br><small style='color:#a7f3d0'>Features: {' · '.join(MODEL_FEATURES)}</small></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='model-badge-err'>❌ &nbsp;Không tìm thấy <code>{MODEL_FILE}</code><br><small>Đặt file pkl cùng thư mục app</small></div>", unsafe_allow_html=True)

    st.markdown("---")

    # File upload
    st.markdown("**📂 Dữ liệu thời tiết**")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")

    csv_bytes = None
    if uploaded_file:
        csv_bytes = uploaded_file.getvalue()
    else:
        DEFAULT_DATA_PATHS = [
            os.path.join("data", "camau_weather.csv"),
            "camau_weather.csv",
        ]
        for dp in DEFAULT_DATA_PATHS:
            if os.path.exists(dp):
                try:
                    with open(dp, "rb") as f:
                        csv_bytes = f.read()
                    break
                except Exception:
                    pass

    if csv_bytes:
        h = hashlib.md5(csv_bytes).hexdigest()

        # Only reprocess if file changed
        if st.session_state.file_hash != h:
            with st.spinner("Đang xử lý dữ liệu…"):
                st.session_state.df        = preprocess_cached(csv_bytes)
                st.session_state.df_feat   = build_features_cached(csv_bytes)
                st.session_state.file_hash = h
                if models_ready():
                    st.session_state.model_metrics = compute_metrics_cached(csv_bytes, st.session_state.model)

        df_info = st.session_state.df
        st.success(f"✅ **{len(df_info):,} ngày** · {len(df_info.columns)} cột")
        if "datetime" in df_info.columns:
            st.caption(f"📅 {df_info['datetime'].min().date()} → {df_info['datetime'].max().date()}")
        if not uploaded_file:
            st.caption("ℹ️ Đang dùng dữ liệu mặc định (`data/camau_weather.csv`)")

    st.markdown("---")

    # Chatbot
    st.markdown("**🤖 Chatbot**")
    chat_box = st.container(height=320)
    with chat_box:
        if not st.session_state.messages:
            st.markdown("<div class='chat-bubble-bot'>👋 Xin chào! Hỏi tôi về dữ liệu thời tiết nhé.</div>", unsafe_allow_html=True)
        for msg in st.session_state.messages[-30:]:
            if msg["role"] == "user":
                st.markdown(f"<div class='chat-bubble-user'>{msg['content']}</div>", unsafe_allow_html=True)
            else:
                with st.chat_message("assistant"):
                    st.markdown(msg["content"])

    if prompt := st.chat_input("Hỏi về nhiệt độ, mưa, model…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        reply = chatbot_reply(prompt, st.session_state.df, st.session_state.model_metrics)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.session_state.messages and st.button("🗑️ Xoá hội thoại", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class='page-hero'>
    <div class='badge'>Cà Mau · Linear Regression · Weather Forecast</div>
    <h1>🌤️ WeatherIQ</h1>
    <p>Phân tích dữ liệu thời tiết lịch sử &amp; dự đoán nhiệt độ tối đa ngày mai</p>
</div>
""", unsafe_allow_html=True)

df       = st.session_state.df
metrics  = st.session_state.model_metrics
df_feat  = st.session_state.df_feat

tabs = st.tabs(["📋 Tổng quan", "📊 Biểu đồ", "🔬 Phân tích sâu", "🎯 Dự đoán"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — TỔNG QUAN
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    if df is None:
        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.info("👆 Upload file CSV ở sidebar để bắt đầu phân tích.")
            st.markdown("""
**Hướng dẫn nhanh:**

| Bước | Thao tác |
|------|----------|
| 1 | Đặt `linear_regression_model.pkl` cùng thư mục app |
| 2 | Upload CSV dữ liệu thời tiết (sidebar) |
| 3 | Xem phân tích tại các tab |
| 4 | Dự đoán tại tab **🎯 Dự đoán** |
            """)
        with col2:
            if models_ready():
                st.success("✅ Model đã sẵn sàng — chỉ cần upload CSV!")
            else:
                st.warning(f"⚠️ Cần file `{MODEL_FILE}` để dự đoán.")
    else:
        # KPI strip
        kpi_items = [
            ("Tổng số ngày", f"{len(df):,}", "blue", "📅"),
        ]
        for col, label, color, icon in [
            ("tempmax",   "TB Tempmax",  "red",    "🌡️"),
            ("humidity",  "TB Độ ẩm",   "blue",   "💧"),
            ("windspeed", "TB Gió",      "green",  "💨"),
            ("precip",    "TB Mưa/ngày","purple", "🌧️"),
        ]:
            if col in df.columns:
                unit = "°C" if "temp" in col else ("%" if col == "humidity" else (" km/h" if col == "windspeed" else " mm"))
                kpi_items.append((f"TB {label.replace('TB ','')}", f"{df[col].mean():.1f}{unit}", color, icon))

        cols = st.columns(len(kpi_items))
        color_map = {"blue": C_BLUE, "red": C_RED, "green": C_GREEN, "purple": C_PURPLE}
        for i, (label, value, color, icon) in enumerate(kpi_items):
            with cols[i]:
                st.markdown(f"""
                <div class='kpi-card {color}'>
                    <div class='kpi-value' style='color:{color_map[color]}'>{value}</div>
                    <div class='kpi-label'>{icon} {label}</div>
                </div>
                """, unsafe_allow_html=True)

        # Model metrics strip
        if models_ready() and metrics:
            r2_color = "#10b981" if metrics['R2'] > 0.9 else ("#f59e0b" if metrics['R2'] > 0.75 else "#ef4444")
            st.markdown(f"""
            <div class='metrics-strip' style='margin-top:20px'>
                <span style='font-size:0.82rem;color:#0369a1;font-weight:600'>🤖 Linear Regression</span>
                <div class='ms-divider'></div>
                <div class='ms-item'><div class='ms-lbl'>R²</div><div class='ms-val' style='color:{r2_color}'>{metrics['R2']}</div></div>
                <div class='ms-divider'></div>
                <div class='ms-item'><div class='ms-lbl'>MAE</div><div class='ms-val'>{metrics['MAE']}°C</div></div>
                <div class='ms-divider'></div>
                <div class='ms-item'><div class='ms-lbl'>RMSE</div><div class='ms-val'>{metrics['RMSE']}°C</div></div>
                <div class='ms-divider'></div>
                <div class='ms-item'><div class='ms-lbl'>Test set</div><div class='ms-val'>{metrics['n_test']} ngày</div></div>
            </div>
            """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='section-title'>📋 Xem trước dữ liệu</div>", unsafe_allow_html=True)
            st.dataframe(df.head(10), use_container_width=True, height=280)
        with c2:
            st.markdown("<div class='section-title'>🔍 Chất lượng dữ liệu</div>", unsafe_allow_html=True)
            quality = pd.DataFrame({
                "Cột":       df.columns,
                "Kiểu":      df.dtypes.values,
                "Thiếu":     df.isnull().sum().values,
                "Thiếu %":   (df.isnull().sum().values / len(df) * 100).round(1),
                "Unique":    df.nunique().values,
            })
            st.dataframe(quality, use_container_width=True, hide_index=True, height=280)

        st.markdown("<div class='section-title'>💡 Nhận xét tự động</div>", unsafe_allow_html=True)
        insight_cols = st.columns(2)
        insights = auto_insights(df)
        for i, ins in enumerate(insights):
            with insight_cols[i % 2]:
                st.info(ins)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BIỂU ĐỒ
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    if df is None:
        st.info("Upload CSV để xem biểu đồ.")
    else:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()

        # Temperature over time
        if "tempmax" in df.columns and "datetime" in df.columns:
            st.markdown("<div class='section-title'>🌡️ Nhiệt độ theo thời gian</div>", unsafe_allow_html=True)
            fig, ax = make_fig(10, 3.8)
            if "tempmin" in df.columns:
                ax.fill_between(df["datetime"], df["tempmin"], df["tempmax"],
                                alpha=0.12, color=C_RED, label="Vùng tempmin–tempmax")
            ax.plot(df["datetime"], df["tempmax"], color=C_RED, linewidth=1.4, label="Tempmax", alpha=0.9)
            if "temp" in df.columns:
                ax.plot(df["datetime"], df["temp"], color=C_BLUE, linewidth=1, alpha=0.7, label="Nhiệt TB", linestyle="--")
            if "tempmin" in df.columns:
                ax.plot(df["datetime"], df["tempmin"], color=C_PURPLE, linewidth=0.8, alpha=0.6, label="Tempmin")
            ax.set_xlabel("Ngày"); ax.set_ylabel("°C"); ax.legend(fontsize=8)
            plt.xticks(rotation=25, ha="right", fontsize=8)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        # Predicted vs Actual
        if models_ready() and metrics:
            st.markdown("<div class='section-title'>🎯 Predicted vs Actual (test set)</div>", unsafe_allow_html=True)
            fig, axes = make_fig(14, 4, ncols=2)
            axes[0].plot(metrics['actuals'], label='Actual', color=C_BLUE, linewidth=1.3)
            axes[0].plot(metrics['preds'],   label='Predicted', color=C_RED, linewidth=1.1, linestyle='--', alpha=0.85)
            axes[0].set_title('Predicted vs Actual — Tempmax', fontsize=10)
            axes[0].set_xlabel('Ngày trong test set'); axes[0].set_ylabel('°C'); axes[0].legend(fontsize=8)

            mn, mx = metrics['actuals'].min(), metrics['actuals'].max()
            axes[1].scatter(metrics['actuals'], metrics['preds'], alpha=0.35, s=12, color=C_BLUE)
            axes[1].plot([mn, mx], [mn, mx], color=C_RED, linewidth=1.3, linestyle='--', label='Perfect fit')
            axes[1].set_title('Scatter: Actual vs Predicted', fontsize=10)
            axes[1].set_xlabel('Actual (°C)'); axes[1].set_ylabel('Predicted (°C)'); axes[1].legend(fontsize=8)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        # Other indicators
        plot_cols = [c for c in ["humidity","windspeed","cloudcover","uvindex","precip","sealevelpressure"] if c in df.columns]
        if plot_cols and "datetime" in df.columns:
            st.markdown("<div class='section-title'>📈 Các chỉ số khác</div>", unsafe_allow_html=True)
            sel = st.multiselect("Chọn chỉ số", plot_cols, default=plot_cols[:2], key="chart_sel")
            if sel:
                fig, ax = make_fig(10, 3.5)
                palette = [C_BLUE, C_RED, C_GREEN, C_PURPLE, C_AMBER, "#06b6d4"]
                for i, c in enumerate(sel):
                    ax.plot(df["datetime"], df[c], label=c, color=palette[i % len(palette)], linewidth=1.2)
                ax.legend(fontsize=8); plt.xticks(rotation=25, ha="right", fontsize=8)
                plt.tight_layout(); st.pyplot(fig); plt.close()

        # Distribution
        if num_cols:
            st.markdown("<div class='section-title'>📊 Phân phối & Box plot</div>", unsafe_allow_html=True)
            default_col = next((c for c in ["tempmax","temp","humidity"] if c in num_cols), num_cols[0])
            sel_col = st.selectbox("Chọn cột", num_cols, index=num_cols.index(default_col), key="dist_sel")
            fig, axes = make_fig(12, 3.8, ncols=2)
            axes[0].hist(df[sel_col].dropna(), bins=40, color=C_BLUE, edgecolor="white", alpha=0.85, linewidth=0.4)
            axes[0].axvline(df[sel_col].mean(), color=C_RED, linestyle="--", linewidth=1.2, label=f"Mean: {df[sel_col].mean():.1f}")
            axes[0].set_title(f"Phân phối — {sel_col}", fontsize=10); axes[0].legend(fontsize=8)
            bp = axes[1].boxplot(df[sel_col].dropna(), patch_artist=True, vert=True,
                                 boxprops=dict(facecolor=C_BLUE, color=C_BLUE, alpha=0.6),
                                 whiskerprops=dict(color=C_TEXT, linewidth=1.2),
                                 capprops=dict(color=C_TEXT, linewidth=1.2),
                                 medianprops=dict(color=C_RED, linewidth=2),
                                 flierprops=dict(marker='o', markerfacecolor=C_AMBER, markersize=3, alpha=0.5))
            axes[1].set_title(f"Box plot — {sel_col}", fontsize=10)
            plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PHÂN TÍCH SÂU
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    if df is None:
        st.info("Upload CSV để phân tích.")
    else:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()

        # Correlation with target
        if len(num_cols) >= 3:
            st.markdown("<div class='section-title'>🔥 Tương quan với Target — tempmax(T+1)</div>", unsafe_allow_html=True)
            base_cols = [c for c in ["tempmax","tempmin","temp","humidity","windspeed",
                                     "cloudcover","uvindex","precip","sealevelpressure","dew"] if c in num_cols]
            df_corr = df[base_cols].copy()
            df_corr["target (T+1)"] = df["tempmax"].shift(-1)
            df_corr.dropna(inplace=True)
            corr = df_corr.corr()
            target_corr = corr["target (T+1)"].drop("target (T+1)").sort_values()

            fig, axes = make_fig(14, 4, ncols=2)

            # Bar chart
            bar_colors = [C_RED if v > 0 else C_BLUE for v in target_corr.values]
            bars = axes[0].barh(target_corr.index, target_corr.values,
                                color=bar_colors, alpha=0.8, edgecolor="white", linewidth=0.5)
            for bar in bars:
                v = bar.get_width()
                axes[0].text(v + (0.01 if v >= 0 else -0.01),
                             bar.get_y() + bar.get_height()/2,
                             f"{v:.3f}", va='center', ha='left' if v >= 0 else 'right', fontsize=8)
            axes[0].axvline(0, color=C_TEXT, linewidth=0.8, alpha=0.5)
            axes[0].set_title("Pearson r vs tempmax ngày mai", fontsize=10)
            axes[0].set_xlabel("Pearson r")

            # Heatmap (subset)
            axes[1].axis("off")
            top_feats = target_corr.abs().nlargest(5).index.tolist() + ["target (T+1)"]
            sub_corr = df_corr[top_feats].corr()
            ax_heat = fig.add_axes([0.55, 0.12, 0.43, 0.76])
            ax_heat.set_facecolor(C_BG)
            sns.heatmap(sub_corr, annot=True, fmt=".2f", cmap="RdYlBu_r",
                        ax=ax_heat, linewidths=0.5, linecolor="white",
                        annot_kws={"size": 8}, square=True)
            ax_heat.set_title("Top-5 features × target", fontsize=9, pad=8)
            plt.xticks(rotation=40, ha="right", fontsize=7)
            plt.yticks(rotation=0, fontsize=7)
            plt.tight_layout(); st.pyplot(fig); plt.close()

        # Monthly seasonality
        if "datetime" in df.columns and "tempmax" in df.columns:
            st.markdown("<div class='section-title'>📅 Tempmax theo tháng</div>", unsafe_allow_html=True)
            df["_month"] = df["datetime"].dt.month
            monthly = df.groupby("_month")["tempmax"].agg(["mean","min","max"]).reset_index()
            month_lbl = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]

            fig, ax = make_fig(10, 3.5)
            ax.fill_between(monthly["_month"], monthly["min"], monthly["max"],
                            alpha=0.18, color=C_RED, label="Min–Max")
            ax.plot(monthly["_month"], monthly["mean"], marker="o", color=C_RED,
                    linewidth=2, markersize=6, label="TB tháng")
            ax.set_xticks(monthly["_month"])
            ax.set_xticklabels([month_lbl[m-1] for m in monthly["_month"]])
            ax.set_xlabel("Tháng"); ax.set_ylabel("Tempmax (°C)"); ax.legend(fontsize=8)
            plt.tight_layout(); st.pyplot(fig); plt.close()
            df.drop(columns=["_month"], inplace=True, errors="ignore")

        # Feature coefficients
        if models_ready():
            st.markdown("<div class='section-title'>📊 Hệ số hồi quy — Linear Regression</div>", unsafe_allow_html=True)
            try:
                lr = st.session_state.model.named_steps['model']
                coef_df = pd.DataFrame({'Feature': MODEL_FEATURES, 'Coeff': lr.coef_}).sort_values('Coeff')
                fig, ax = make_fig(8, 3.2)
                bar_colors = [C_RED if c > 0 else C_BLUE for c in coef_df['Coeff']]
                ax.barh(coef_df['Feature'], coef_df['Coeff'], color=bar_colors, alpha=0.85, edgecolor="white")
                ax.axvline(0, color=C_TEXT, linewidth=0.8, alpha=0.5)
                ax.set_title(f"Hệ số hồi quy (intercept: {lr.intercept_:.4f})", fontsize=10)
                ax.set_xlabel("Coefficient")
                for i, (feat, val) in enumerate(zip(coef_df['Feature'], coef_df['Coeff'])):
                    ax.text(val + (0.001 if val >= 0 else -0.001), i,
                            f"{val:.4f}", va='center', ha='left' if val >= 0 else 'right', fontsize=8)
                plt.tight_layout(); st.pyplot(fig); plt.close()
            except Exception:
                st.info("Không truy cập được hệ số model (pipeline không có named step 'model').")

        # Descriptive stats
        st.markdown("<div class='section-title'>📐 Thống kê mô tả</div>", unsafe_allow_html=True)
        base_num = [c for c in ["tempmax","tempmin","temp","humidity","windspeed","precip",
                                 "cloudcover","uvindex","sealevelpressure"] if c in num_cols]
        st.dataframe(df[base_num].describe().round(3).T, use_container_width=True)

        # Outlier detection
        st.markdown("<div class='section-title'>🚨 Outlier Detection (IQR method)</div>", unsafe_allow_html=True)
        outlier_rows = []
        for col in base_num:
            Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            IQR = Q3 - Q1
            n_out = ((df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)).sum()
            pct   = round(n_out / len(df) * 100, 1)
            flag  = "🔴 Cao" if pct > 5 else ("🟡 Vừa" if pct > 2 else "🟢 OK")
            outlier_rows.append({"Cột": col, "Q1": round(Q1,2), "Q3": round(Q3,2),
                                  "IQR": round(IQR,2), "Outliers": n_out,
                                  "Outlier %": pct, "Mức độ": flag})
        st.dataframe(pd.DataFrame(outlier_rows), use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — DỰ ĐOÁN
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("<div class='section-title'>🎯 Dự đoán tempmax ngày mai</div>", unsafe_allow_html=True)

    if not models_ready():
        st.error(f"❌ Không tìm thấy `{MODEL_FILE}`. Đặt file pkl cùng thư mục với app.py")
    else:
        # Metrics info bar
        if metrics:
            r2_color = "#10b981" if metrics['R2'] > 0.9 else ("#f59e0b" if metrics['R2'] > 0.75 else "#ef4444")
            st.markdown(f"""
            <div class='metrics-strip'>
                <span style='font-size:0.82rem;font-weight:600;color:#0369a1'>🤖 Model đang dùng: Linear Regression</span>
                <div class='ms-divider'></div>
                <div class='ms-item'><div class='ms-lbl'>R²</div><div class='ms-val' style='color:{r2_color}'>{metrics['R2']}</div></div>
                <div class='ms-divider'></div>
                <div class='ms-item'><div class='ms-lbl'>MAE</div><div class='ms-val'>{metrics['MAE']}°C</div></div>
                <div class='ms-divider'></div>
                <div class='ms-item'><div class='ms-lbl'>RMSE</div><div class='ms-val'>{metrics['RMSE']}°C</div></div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("Nhập thông số thời tiết **hôm nay** để dự đoán tempmax ngày mai:")

        # Defaults from last row
        if df_feat is not None:
            last_row = df_feat.iloc[-1][MODEL_FEATURES].to_dict()
            if df is not None:
                st.caption(f"📅 Giá trị mặc định lấy từ ngày **{df['datetime'].iloc[-1].date()}** (ngày cuối trong CSV)")
        else:
            last_row = {f: 0.0 for f in MODEL_FEATURES}

        labels = {
            'tempmax':       ('Tempmax hôm nay', '°C', '🌡️'),
            'tempmin':       ('Tempmin hôm nay',  '°C', '❄️'),
            'dew':           ('Điểm sương (Dew)', '°C', '💧'),
            'humidity':      ('Độ ẩm',            '%',  '💦'),
            'cloudcover':    ('Mây che phủ',       '%',  '☁️'),
            'tempmax_roll7': ('Tempmax TB 7 ngày', '°C', '📊'),
        }

        input_vals = {}
        c1, c2, c3 = st.columns(3)
        for i, f in enumerate(MODEL_FEATURES):
            lbl, unit, icon = labels[f]
            col_target = [c1, c2, c3][i % 3]
            with col_target:
                default_val = float(last_row.get(f, 0.0))
                input_vals[f] = st.number_input(
                    f"{icon} {lbl} ({unit})", value=default_val, step=0.1, format="%.1f", key=f"inp_{f}"
                )

        st.markdown("<br>", unsafe_allow_html=True)
        btn_col, _ = st.columns([1, 2])
        with btn_col:
            predict_clicked = st.button("⚡ Dự đoán tempmax ngày mai", type="primary", use_container_width=True)

        if predict_clicked:
            try:
                pred = predict_tomorrow(input_vals)
                mae  = metrics['MAE'] if metrics else "N/A"
                lo   = round(pred - (mae if isinstance(mae, float) else 0), 1)
                hi   = round(pred + (mae if isinstance(mae, float) else 0), 1)

                st.markdown(f"""
                <div class='predict-result'>
                    <div class='pr-label'>Dự đoán Tempmax Ngày Mai — Linear Regression</div>
                    <div class='pr-value'>{pred:.1f}°C</div>
                    <div class='pr-note'>Khoảng tin cậy (± MAE): {lo}°C – {hi}°C</div>
                </div>
                """, unsafe_allow_html=True)

                # Show input summary
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**📋 Thông số đã nhập:**")
                summary_data = {labels[f][0]: f"{v:.1f} {labels[f][1]}" for f, v in input_vals.items()}
                st.dataframe(pd.DataFrame([summary_data]), use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"Lỗi khi dự đoán: {e}")
