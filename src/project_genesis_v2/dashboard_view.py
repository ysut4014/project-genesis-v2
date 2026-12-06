"""Read-only Streamlit screens. No training, prediction, connection, or orders."""
from pathlib import Path

import altair as alt
import streamlit as st

from .comparison import RULES
from .dashboard_data import DashboardDataError, PARTITIONS, PARTITION_LABELS, STEP, load_dashboard_run, utc_text
from .operations_view import render_operations_demo
from .quality_view import render_quality
from .trading import HOLD_BARS, settled_cost

SCREEN_A = "A・ダッシュボード"
SCREEN_B = "B・稼働状況"
SCREEN_C = "C・データ品質"

NAVY = "#0b1726"
PANEL = "#12263a"
MINT = "#5eead4"
SCORE = "#9ecbff"
GRID = "#1e3a52"
MUTED = "#9fb3c8"
TEXT = "#e7eef6"


def timeline_chart(run, partition):
    part = run.periods[partition]
    rows = run.timeline(partition)
    x = alt.X("available_at:T", title="確定仮定時刻（UTC）",
              scale=alt.Scale(type="utc", domain=[(part["start"]+STEP).isoformat(), part["end"].isoformat()]),
              axis=alt.Axis(format="%m/%d %H:%M", labelAngle=0, tickCount=5))
    base = alt.Chart(alt.Data(values=rows)).encode(x=x)
    tooltip = [alt.Tooltip("足開始UTC:N"), alt.Tooltip("確定仮定UTC:N"),
               alt.Tooltip("close:Q", title="人工終値", format=".6f"),
               alt.Tooltip("score:Q", title="GRUスコア", format=".6f")]
    price = (base.transform_filter(alt.datum.close != None)  # noqa: E711
             .mark_line(color=MINT, strokeWidth=2, point=alt.OverlayMarkDef(size=10, opacity=.25))
             .encode(y=alt.Y("close:Q", title="人工価格 · USD/JPY想定", scale=alt.Scale(zero=False)),
                     detail=alt.Detail("close_segment:N"), tooltip=tooltip).properties(height=150))
    score_line = (base.transform_filter(alt.datum.score != None)  # noqa: E711
                  .mark_line(color=SCORE, strokeWidth=2, point=alt.OverlayMarkDef(size=10, opacity=.3))
                  .encode(y=alt.Y("score:Q", title="GRU上昇スコア", scale=alt.Scale(domain=[0, 1])),
                          detail=alt.Detail("score_segment:N"), tooltip=tooltip))
    threshold = (alt.Chart(alt.Data(values=[{"threshold": 0.5}])).mark_rule(strokeDash=[4, 4], color=MUTED)
                 .encode(y="threshold:Q"))
    score = alt.layer(score_line, threshold).resolve_scale(y="shared").properties(height=120)
    return (alt.vconcat(price, score, spacing=10).resolve_scale(x="shared")
            .configure(background="transparent")
            .configure_view(stroke=None, fill=PANEL)
            .configure_axis(gridColor=GRID, labelColor=MUTED, titleColor=TEXT, domainColor=GRID))


def signed_pnl(value):
    return f"{value:+.4f}"


def render_dashboard(project_root, default_directory="artifacts/gru-dashboard-demo"):
    st.set_page_config(page_title="Genesis V2 | GRU人工データ検証", layout="wide")
    st.markdown(f"""<style>
    .stApp {{background:{NAVY}; color:{TEXT};}}
    [data-testid="stHeader"], [data-testid="stDecoration"], [data-testid="stToolbar"] {{background:{NAVY};}}
    .block-container {{padding-top:1.4rem; padding-bottom:1.2rem; max-width:1500px;}}
    h1 {{font-size:1.7rem !important; margin-bottom:0 !important; color:{TEXT};}}
    h2,h3 {{font-size:1.02rem !important; padding-top:0.2rem !important; color:{TEXT};}}
    p, label, span {{color:{TEXT};}}
    [data-testid="stCaptionContainer"] {{color:{MUTED};}}
    [data-testid="stMetric"] {{
        background:{PANEL}; border:1px solid {GRID}; border-left:3px solid {MINT};
        border-radius:12px; padding:0.7rem 0.9rem 0.45rem 0.9rem;
    }}
    [data-testid="stMetricLabel"] {{color:{MUTED};}}
    [data-testid="stMetricValue"] {{color:{MINT}; font-size:1.55rem;}}
    [data-testid="stVerticalBlockBorderWrapper"] {{background:{PANEL}; border-color:{GRID};}}
    [data-testid="stColumn"] {{min-width:0;}}
    [data-testid="stVegaLiteChart"] {{max-width:100%; overflow:hidden;}}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
        background:{NAVY}; position:relative; z-index:1;
    }}
    </style>""", unsafe_allow_html=True)
    if "saved_run_directory" not in st.session_state:
        st.session_state.saved_run_directory = str(default_directory)
    screen = st.radio("表示画面", [SCREEN_A, SCREEN_B, SCREEN_C], horizontal=True, index=0, key="screen")
    if screen == SCREEN_B:
        render_operations_demo()
        return
    if screen == SCREEN_C:
        render_quality(project_root)
        return
    if "saved_partition" not in st.session_state:
        st.session_state.saved_partition = PARTITIONS[2]
    if "run_directory" not in st.session_state:
        st.session_state.run_directory = st.session_state.saved_run_directory
    if "partition" not in st.session_state:
        st.session_state.partition = st.session_state.saved_partition
    st.title("Project Genesis V2")
    st.caption("人工データ / オフライン検証 · モデル評価・損益比較 · 閲覧専用・実運用未承認")
    path_column, partition_column = st.columns([4, 1])
    with path_column:
        selected = st.text_input("デモ出力フォルダー", key="run_directory")
    st.session_state.saved_run_directory = selected
    with partition_column:
        partition = st.selectbox("対象区間", PARTITIONS,
                                format_func=lambda value: PARTITION_LABELS[value], key="partition")
    st.session_state.saved_partition = partition
    directory = Path(selected).expanduser()
    if not directory.is_absolute():
        directory = Path(project_root) / directory
    try:
        run = load_dashboard_run(directory)
    except DashboardDataError as exc:
        st.error(f"{exc.code} ｜ {exc}")
        st.caption("この画面は学習や推論を実行しません。READMEのデモCLIで新しい出力を作り、フォルダーを指定してください。")
        st.stop()
    report, part = run.report, run.periods[partition]
    hypothesis = report["initial_hypotheses"]
    hours = hypothesis["horizon"] * 15 / 60
    accuracy = part["accuracy_on_labeled_windows"]
    pnl = run.pnl_table(partition)
    st.caption(f"USD/JPY 想定 · 人工M15 · UTC ｜ モデル実装版 {report['model_version']} ｜ "
               f"PyTorch {report['torch_version']} ｜ 重みSHA-256 {report['model_weights_sha256'][:16]}… ｜ JSON内容照合済み")
    metrics = st.columns(4)
    metrics[0].metric("GRU分類正解率", f"{accuracy:.2%}" if accuracy is not None else "未評価",
                      help="共通評価対象での正解率")
    metrics[1].metric("分類の評価件数", part["labeled_windows"], help="正解ラベルがある判断窓")
    if pnl is None:
        metrics[2].metric("損益の判断時刻", "なし", help="損益検証の判断対象")
        metrics[3].metric("GRUの控除後実現損益", "なし", help="人工単位 · 決済済みのみ")
    else:
        gru_net = next(row["控除後の実現損益（人工単位）"] for row in pnl if row["方式"] == "GRU")
        metrics[2].metric("損益の判断時刻", pnl[0]["判断時刻数"], help="損益検証の判断対象")
        metrics[3].metric("GRUの控除後実現損益", signed_pnl(gru_net), help="人工単位 · 決済済みのみ")
    chart_column, evaluation_column = st.columns([1.45, 1], gap="large")
    with chart_column:
        st.subheader("価格とGRUスコア")
        st.altair_chart(timeline_chart(run, partition), width="stretch", key=f"timeline_{partition}")
        st.caption(f"UTC共通軸。予測なし {part['bars']-part['predicted_count']} 本は補完せず、欠測で線を切ります。"
                   f"点線は分類閾値（{RULES['gru']}）。")
    with evaluation_column:
        st.subheader("分類比較")
        st.dataframe(run.evaluations(partition), hide_index=True, width="stretch", key=f"evaluation_table_{partition}",
                     column_config={"ラベル付き評価件数": st.column_config.TextColumn("評価件数")})
        if "model_comparison" in report:
            majority = report["model_comparison"]["majority"]
            st.caption(f"3方式で同じUTC時刻・正解ラベルの {part['labeled_windows']} 件を評価。推論 {part['predicted_count']} 件とは別です。"
                       f"多数派は学習区間だけで決定（クラス{majority['predicted_class']}）。")
        else:
            st.caption("基準モデルの評価結果は出力JSONにないため未評価。比較値は作成しません。")
        st.markdown("**混同行列（正解→予測）**" if "model_comparison" in report else "**GRU混同行列（行＝正解、列＝予測）**")
        st.dataframe(run.confusion_rows(partition), hide_index=True, width="stretch", key=f"confusion_table_{partition}")
        st.caption(f"クラス1：{hours:g}時間先リターン > 0。学習区間の評価はin-sampleの学習診断です。")
    st.subheader(f"オフライン損益比較 ｜ {PARTITION_LABELS[partition]}")
    if pnl is None:
        st.caption("損益結果なし")
    else:
        st.dataframe(pnl, hide_index=True, width="stretch", key=f"pnl_table_{partition}")
        st.caption(f"4方式で同じ判断時刻 {pnl[0]['判断時刻数']} 件。分類の評価件数とは別です。"
                   "単位は人工単位。未決済の保有は件数だけを表示し、実現損益には含めていません。")
    st.subheader("検証条件")
    st.caption(f"人工データのみ ｜ 入力窓 {hypothesis['window_size']} 本 ｜ 隠れ次元 {hypothesis['hidden_size']} ｜ "
               f"{hours:g}時間先ラベル（{hypothesis['horizon']}本） ｜ 学習区間だけで標準化fit {report['standardizer_fit_rows']} 行 ｜ 初期仮説")
    conditions = [{"区間": PARTITION_LABELS[name], "開始（UTC）": utc_text(p["start"]),
                   "終了・含まない（UTC）": utc_text(p["end"]), "M15本数": p["bars"],
                   "推論件数": p["predicted_count"], "ラベル付き評価件数": p["labeled_windows"]}
                  for name, p in run.periods.items()]
    st.dataframe(conditions, hide_index=True, width="stretch", key="conditions_table")
    st.caption(f"買いのみ・最大1ポジション ｜ 次の連続足の始値で約定 ｜ 約定足の開始から{HOLD_BARS}本後の始値で決済 ｜ "
               f"往復費用 {settled_cost():.2f}（人工単位）")
