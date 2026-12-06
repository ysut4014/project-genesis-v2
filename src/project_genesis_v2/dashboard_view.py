"""One read-only Streamlit page; no training, prediction or weight loading."""
from pathlib import Path

import altair as alt
import streamlit as st

from .dashboard_data import DashboardDataError, PARTITIONS, PARTITION_LABELS, STEP, load_dashboard_run, utc_text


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
             .mark_line(color="#238581", strokeWidth=2, point=alt.OverlayMarkDef(size=10, opacity=.25))
             .encode(y=alt.Y("close:Q", title="人工終値（任意単位）", scale=alt.Scale(zero=False)),
                     detail=alt.Detail("close_segment:N"), tooltip=tooltip).properties(height=135))
    score = (base.transform_filter(alt.datum.score != None)  # noqa: E711
             .mark_line(color="#5268c1", strokeWidth=2, point=alt.OverlayMarkDef(size=10, opacity=.3))
             .encode(y=alt.Y("score:Q", title="GRUスコア P(up)", scale=alt.Scale(domain=[0, 1])),
                     detail=alt.Detail("score_segment:N"), tooltip=tooltip).properties(height=110))
    return (alt.vconcat(price, score, spacing=10).resolve_scale(x="shared")
            .configure_view(stroke=None).configure_axis(gridColor="#e9edf3", labelColor="#667085", titleColor="#475467"))


def render_dashboard(project_root, default_directory="artifacts/gru-dashboard-demo"):
    st.set_page_config(page_title="Genesis V2 | GRU人工データ検証", layout="wide")
    st.markdown("""<style>
    .block-container {padding-top:1.5rem; padding-bottom:1rem; max-width:1500px;}
    h1 {font-size:1.8rem !important; margin-bottom:0 !important;}
    h2,h3 {font-size:1.05rem !important; padding-top:0.25rem !important;}
    [data-testid="stMetricValue"] {font-size:1.65rem;}
    </style>""", unsafe_allow_html=True)
    st.title("Project Genesis V2")
    st.caption("人工M15 · 単方向GRUの検証結果 ／ 閲覧専用・実運用未承認")
    path_column, partition_column = st.columns([4, 1])
    with path_column:
        selected = st.text_input("デモ出力フォルダー", value=str(default_directory), key="run_directory")
    with partition_column:
        partition = st.selectbox("表示区間", PARTITIONS, index=2,
                                format_func=lambda value: PARTITION_LABELS[value], key="partition")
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
    st.caption(f"モデル実装版 {report['model_version']} ｜ PyTorch {report['torch_version']} ｜ "
               f"重みSHA-256 {report['model_weights_sha256'][:16]}… ｜ JSON内容照合済み")
    metrics = st.columns(4)
    for column, label, value in zip(metrics,
            ("GRU評価件数", "正解率", "推論件数", "評価ラベルなし"),
            (part["labeled_windows"], f"{accuracy:.2%}" if accuracy is not None else "未評価",
             part["predicted_count"], part["predicted_count"]-part["labeled_windows"])):
        column.metric(label, value)
    chart_column, evaluation_column = st.columns([1.45, 1], gap="large")
    with chart_column:
        st.subheader("時系列 ｜ 人工価格とGRUスコア")
        st.altair_chart(timeline_chart(run, partition), width="stretch", key="timeline")
        st.caption(f"足開始＋15分の確定仮定時刻でUTC対応。予測なし {part['bars']-part['predicted_count']} 本は補完せず、欠測で線を切ります。")
    with evaluation_column:
        st.subheader(f"モデル比較 ｜ {PARTITION_LABELS[partition]}")
        st.dataframe(run.evaluations(partition), hide_index=True, width="stretch", key="evaluation_table",
                     column_config={"ラベル付き評価件数": st.column_config.TextColumn("評価件数")})
        if "model_comparison" in report:
            majority = report["model_comparison"]["majority"]
            st.caption(f"3方式で同じUTC時刻・正解ラベルの {part['labeled_windows']} 件を評価。推論 {part['predicted_count']} 件とは別です。"
                       f"多数派は学習区間だけで決定（クラス{majority['predicted_class']}）。")
        else:
            st.caption("基準モデルの評価結果は出力JSONにないため未評価。比較値は作成しません。")
        st.markdown("**混同行列（正解→予測）**" if "model_comparison" in report else "**GRU混同行列（行＝正解、列＝予測）**")
        st.dataframe(run.confusion_rows(partition), hide_index=True, width="stretch", key="confusion_table")
        st.caption(f"クラス1：{hours:g}時間先リターン > 0。学習区間の評価はin-sampleの学習診断です。")
    st.subheader("検証条件")
    st.caption(f"人工データのみ ｜ 入力窓 {hypothesis['window_size']} 本 ｜ 隠れ次元 {hypothesis['hidden_size']} ｜ "
               f"{hours:g}時間先ラベル（{hypothesis['horizon']}本） ｜ 学習区間だけで標準化fit {report['standardizer_fit_rows']} 行 ｜ 初期仮説")
    conditions = [{"区間": PARTITION_LABELS[name], "開始（UTC）": utc_text(p["start"]),
                   "終了・含まない（UTC）": utc_text(p["end"]), "M15本数": p["bars"],
                   "推論件数": p["predicted_count"], "ラベル付き評価件数": p["labeled_windows"]}
                  for name, p in run.periods.items()]
    st.dataframe(conditions, hide_index=True, width="stretch", key="conditions_table")
    st.subheader(f"オフライン損益 ｜ {PARTITION_LABELS[partition]}")
    pnl = run.pnl_table(partition)
    if pnl is None:
        st.caption("損益結果なし")
    else:
        st.dataframe(pnl, hide_index=True, width="stretch", key="pnl_table")
        st.caption(f"4方式で同じ判断時刻 {pnl[0]['判断時刻数']} 件。分類の評価件数とは別です。"
                   "単位は人工単位。未決済の保有は件数だけを表示し、実現損益には含めていません。")
