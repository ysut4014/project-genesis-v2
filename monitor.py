"""Read-only Streamlit view for an artificial replay snapshot."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import streamlit as st

from project_genesis_v2.dashboard_data import DashboardDataError
from project_genesis_v2.demo_monitor import read_snapshot

JST = timezone(timedelta(hours=9))
STATUS_TEXT = {"preparing": "準備中", "running": "再生中", "complete": "完了", "error": "停止"}
ERROR_TEXT = {
    "invalid_run": "人工デモの出力を読み込めません。",
    "interrupted": "再生が中断されました。",
    "write_error": "監視データの保存に失敗しました。",
}

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--monitor-directory", type=Path, default=Path("artifacts/phone-monitor"))
args, _ = parser.parse_known_args()

st.set_page_config(page_title="Genesis V2 | デモ監視", layout="centered")
st.title("デモ検証モニター")
st.caption("保存済み人工データの再生 · テスト区間 · GRU")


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


render_snapshot()
