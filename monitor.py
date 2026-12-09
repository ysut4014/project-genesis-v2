"""Read-only Streamlit view for an artificial replay snapshot."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import altair as alt
import streamlit as st

from project_genesis_v2.dashboard_data import DashboardDataError
from project_genesis_v2.demo_monitor import read_snapshot
from project_genesis_v2.market_monitor import load_market_snapshot
from project_genesis_v2.position_monitor import totals

JST = timezone(timedelta(hours=9))
STATUS_TEXT = {"preparing": "準備中", "running": "再生中", "complete": "完了", "error": "停止"}
ERROR_TEXT = {
    "invalid_run": "人工デモの出力を読み込めません。",
    "interrupted": "再生が中断されました。",
    "write_error": "監視データの保存に失敗しました。",
}

parser = argparse.ArgumentParser(add_help=False)
directories = parser.add_mutually_exclusive_group()
directories.add_argument("--monitor-directory", type=Path, default=Path("artifacts/phone-monitor"))
directories.add_argument("--market-directory", type=Path)
args, _ = parser.parse_known_args()

st.set_page_config(page_title="Genesis V2 | デモ監視", layout="centered")


@st.fragment(run_every="2s")
def render_snapshot():
    try:
        snapshot = read_snapshot(args.monitor_directory)
    except DashboardDataError as exc:
        if exc.code == "missing_file":
            st.info("監視データの初回保存を待っています。")
        else:
            st.error("監視データを読み込めません。")
        return
    updated = snapshot["updated_at"]
    state = snapshot["status"]
    st.caption("最終更新 " + updated.astimezone(JST).strftime("%Y-%m-%d %H:%M:%S JST"))
    stale_after = 120 if state == "preparing" else max(10, 3 * snapshot["interval"])
    if state in ("preparing", "running") and datetime.now(timezone.utc) - updated > timedelta(seconds=stale_after):
        st.warning("更新が途絶えています。再生プロセスを確認してください。")
    else:
        st.write(STATUS_TEXT[state])
    if state == "error":
        st.error(ERROR_TEXT[snapshot["error"]])
    if state in ("running", "complete"):
        st.metric("累積実現損益（費用控除後・人工単位）", f"{snapshot['history'][-1]['pnl']:+.4f}")
        st.progress(snapshot["bar"] / snapshot["total_bars"],
                    text=f"{snapshot['bar']} / {snapshot['total_bars']} 本 · 決済 {snapshot['settled_count']} 件")
        st.caption(f"最後に再生した足の開始（UTC） {snapshot['bar_start']}"
                   " · 決済済みの損益を表示")
        st.line_chart(snapshot["history"], x="bar", y="pnl", x_label="再生した足の本数",
                      y_label="累積実現損益（人工単位）", height=210)


@st.fragment(run_every="2s")
def render_market():
    try:
        snapshot = load_market_snapshot(args.market_directory)
    except DashboardDataError as exc:
        if exc.code == "missing_file":
            st.info("MT5デモの初回取得を待っています。")
        else:
            st.error("相場監視データを読み込めません。")
        return

    updated = snapshot["updated_at"]
    st.caption("最終取得処理 " + updated.astimezone(JST).strftime("%Y-%m-%d %H:%M:%S JST"))
    if snapshot["status"] == "error":
        st.error("MT5デモの価格を取得できません。")
        st.text(snapshot["error"])
        return
    if snapshot["status"] == "complete":
        st.info("設定した取得回数に到達しました。下は最後の取得結果です。")
    elif datetime.now(timezone.utc) - updated > timedelta(seconds=max(30, 3 * snapshot["interval"])):
        st.warning("価格の取得処理が途絶えています。表示は最後の取得結果です。")

    bars = snapshot["bars"]
    st.metric("最新の取得足の終値（円）", f"{bars[-1]['close']:.3f}")
    st.caption("最新足の変化を観測 " + snapshot["last_bar_change"].astimezone(JST).strftime("%Y-%m-%d %H:%M:%S JST"))
    points = [{"bar": number, "close": bar["close"]} for number, bar in enumerate(bars, 1)]
    chart = alt.Chart(alt.Data(values=points)).mark_line().encode(
        x=alt.X("bar:Q", title="取得した足の順番（古い順）", scale=alt.Scale(zero=False)),
        y=alt.Y("close:Q", title="終値（円）", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("bar:Q", title="足の順番"),
                 alt.Tooltip("close:Q", title="終値（円）", format=".3f")],
    ).properties(height=230)
    st.altair_chart(chart, width="stretch")


    render_positions(snapshot)


def render_positions(snapshot):
    if "position_error" in snapshot:
        st.subheader("保有ポジション")
        st.error("保有ポジションを取得できません。")
        return
    book = snapshot.get("position_book")
    if book is None:
        return

    rows = book["positions"]
    st.subheader(f"保有ポジション {len(rows)} 件")
    profit, volume_by_symbol = totals(rows)
    digits = book["digits"]
    st.metric("合計含み損益（スワップ別）", f"{profit:+,.{digits}f} {book['currency']}")
    if not rows:
        return
    for symbol, sides in sorted(volume_by_symbol.items()):
        st.text(f"{symbol} · BUY {sides['BUY']:f} ロット · SELL {sides['SELL']:f} ロット")
    for row in rows:
        with st.container(border=True):
            st.text(f"{row['symbol']} · {row['side']} · {row['volume']} ロット")
            st.text(f"チケット {row['ticket']}")
            st.text(f"建値 {row['price_open']}  /  現在価格 {row['price_current']}")
            st.text(f"含み損益 {row['profit']:+,.{digits}f} {book['currency']}")


if args.market_directory is not None:
    st.title("USD/JPY 相場モニター")
    st.caption("MT5デモ口座 · M15 · 端末の0番足を除いた終値")
    render_market()
else:
    st.title("デモ検証モニター")
    st.caption("保存済み人工データの再生 · テスト区間 · GRU")
    render_snapshot()
