"""Sample operations screen. Display only: no connection, order, start, or stop."""
import altair as alt
import streamlit as st

from .comparison import RULES
from .operations_demo import (demo_series, fund_cards, incident_rows, position_rows, signed_yen,
                              status_cards, unrealized_jpy)

NAVY = "#0b1726"
PANEL = "#12263a"
MINT = "#5eead4"
SCORE = "#9ecbff"
GRID = "#1e3a52"
MUTED = "#9fb3c8"
TEXT = "#e7eef6"


def operations_chart(points):
    x = alt.X("at:T", title="時刻（JST）",
              scale=alt.Scale(domain=[points[0]["at"], points[-1]["at"]]),
              axis=alt.Axis(format="%H:%M:%S", labelAngle=0, tickCount=3))
    base = alt.Chart(alt.Data(values=points)).encode(x=x)
    price = (base.mark_line(color=MINT, strokeWidth=2)
             .encode(y=alt.Y("price:Q", title="人工価格 · USD/JPY想定", scale=alt.Scale(zero=False)))
             .properties(height=150))
    score_line = (base.mark_line(color=SCORE, strokeWidth=2)
                  .encode(y=alt.Y("score:Q", title="上昇スコア（GRU）", scale=alt.Scale(domain=[0, 1]))))
    threshold = (alt.Chart(alt.Data(values=[{"threshold": 0.5}])).mark_rule(strokeDash=[4, 4], color=MUTED)
                 .encode(y="threshold:Q"))
    score = alt.layer(score_line, threshold).resolve_scale(y="shared").properties(height=120)
    return (alt.vconcat(price, score, spacing=10).resolve_scale(x="shared")
            .configure(background="transparent")
            .configure_view(stroke=None, fill=PANEL)
            .configure_axis(gridColor=GRID, labelColor=MUTED, titleColor=TEXT, domainColor=GRID))


def _cards(items):
    columns = st.columns(len(items))
    for column, (label, value, note) in zip(columns, items):
        column.metric(label, value, help=note)
        column.caption(note)


def render_operations_demo():
    points = demo_series()
    latest = points[-1]
    st.markdown(
        f'<p style="margin:0 0 0.35rem 0;"><span style="display:inline-block;border:1px solid {MINT};'
        f'color:{MINT};border-radius:999px;padding:0.12rem 0.75rem;font-weight:700;'
        f'letter-spacing:0.12em;font-size:0.95rem;">デモ表示</span></p>',
        unsafe_allow_html=True)
    st.title("稼働状況")
    st.caption("FX自動売買システムの運用状態と口座リスクを確認できます。")
    st.caption("デモ表示のサンプルデータです。MT5への接続、発注、運用の開始・停止は行いません。")
    _cards(status_cards())
    st.subheader("価格とGRUスコア")
    quote = st.columns(2)
    quote[0].metric("人工価格", f"{latest['price']:.3f}", help="サンプルの最終値")
    quote[1].metric("上昇スコア（GRU）", f"{latest['score']:.2f}", help="サンプルの最終値")
    st.altair_chart(operations_chart(points), width="stretch", key="operations_demo_chart")
    st.caption("USD/JPY 想定 · 人工データ · 2秒間隔 · 日本標準時（JST） · サンプル（固定）。"
               f"自動更新はしていません。点線は分類閾値（{RULES['gru']}）。")
    st.subheader("資金状況")
    _cards(fund_cards())
    st.subheader(f"保有ポジション {len(position_rows())} 件")
    st.dataframe(position_rows(), hide_index=True, width="stretch", key="operations_positions")
    st.caption(f"合計 {signed_yen(unrealized_jpy())}")
    st.subheader("異常履歴")
    st.dataframe(incident_rows(), hide_index=True, width="stretch", key="operations_incidents")
    st.caption("直近の異常はサンプルの記録です。サンプルデータのみ · 実際の接続・発注は行いません。")
