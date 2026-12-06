"""Read-only view of inspect-saved-csv and backtest-saved-csv JSON files."""
from pathlib import Path

import streamlit as st

from .quality_data import (
    BACKTEST_METHODS, COST_FIELDS, PARTITION_LABELS, PARTITIONS, QualityDataError,
    load_quality_report, load_saved_csv_backtest, saved_csv_backtest_alignment,
)

IDENTITY_FIELDS = (
    ("csv_sha256", "CSVのSHA-256"),
    ("first_bar_start", "先頭の足開始UTC"),
    ("last_bar_start", "末尾の足開始UTC"),
    ("validation_start", "検証開始UTC"),
    ("test_start", "テスト開始UTC"),
)
METHOD_LABELS = {"train_majority": "学習多数派", "momentum": "1本モメンタム", "no_trade": "取引なし"}
COST_LABELS = {
    "quantity": "数量", "spread": "スプレッド", "slippage": "スリッページ",
    "commission_per_fill": "約定ごとの手数料", "hold_bars": "保有本数", "round_trip_cost": "往復費用",
}


def recorded(report, key):
    return report[key] if key in report else "未記録"


def resolve_path(project_root, selected):
    path = Path(selected).expanduser()
    if not path.is_absolute():
        path = Path(project_root) / path
    return path


def render_quality(project_root):
    st.title("データ品質")
    st.caption("inspect-saved-csv と backtest-saved-csv が書いたJSONを表示します。"
               "CSVの再読込、学習、損益計算、発注は行いません。")
    selected = st.text_input("検査JSON", key="quality_json")
    if not str(selected).strip():
        st.error("missing_file ｜ JSON未指定。inspect-saved-csv の出力ファイルを指定してください。")
        return
    try:
        report = load_quality_report(resolve_path(project_root, selected))
    except QualityDataError as exc:
        st.error(f"{exc.code} ｜ {exc}")
        return
    st.caption(f"{report['series']} · {report['bars']} 本 · 保存済み検査JSON")
    cards = st.columns(5)
    cards[0].metric("出所", report["source"])
    cards[1].metric("価格種別", report["price_type"])
    cards[2].metric("価格が空欄の行", report["missing_field_count"])
    cards[3].metric("欠測したM15", report["absent_slot_count"])
    cards[4].metric("欠損件数", report["missing_count"], help="価格が空欄の行と欠測したM15の合計")
    st.subheader("検査したCSV")
    st.dataframe(
        [{label: recorded(report, key) for key, label in IDENTITY_FIELDS}],
        hide_index=True, width="stretch", key="quality_identity")
    st.caption("SHA-256と開始UTCは検査JSONに書かれた値です。項目がない過去のJSONは未記録と表示します。")
    st.subheader("区間ごとの件数")
    st.dataframe([
        {"区間": PARTITION_LABELS[part["partition"]], "推論窓数": part["inference_windows"],
         "分類の評価対象件数": part["evaluation_count"]}
        for part in report["partitions"]
    ], hide_index=True, width="stretch", key="quality_partitions")
    st.caption("推論窓数と分類の評価対象件数は、検査JSONに書かれた値です。")
    st.subheader("欠損の詳細")
    if not report["missing_fields"] and not report["absent_slots"]:
        st.caption("欠損なし")
    else:
        if report["missing_fields"]:
            st.dataframe([
                {"UTC日時": row["timestamp"], "空欄の価格項目": "、".join(row["fields"])}
                for row in report["missing_fields"]
            ], hide_index=True, width="stretch", key="quality_missing_fields")
        if report["absent_slots"]:
            st.dataframe([
                {"欠測したM15のUTC日時": stamp} for stamp in report["absent_slots"]
            ], hide_index=True, width="stretch", key="quality_absent_slots")
    render_saved_csv_backtest(project_root, report)


def render_saved_csv_backtest(project_root, inspection):
    st.subheader("オフライン損益比較")
    selected = st.text_input("バックテストJSON", key="quality_backtest_json")
    if not str(selected).strip():
        st.caption("バックテストJSON未指定。backtest-saved-csv の出力を指定すると、検査JSONと照合して表示します。")
        return
    try:
        backtest = load_saved_csv_backtest(resolve_path(project_root, selected))
        saved_csv_backtest_alignment(inspection, backtest)
    except QualityDataError as exc:
        st.error(f"{exc.code} ｜ {exc}")
        return
    st.caption(f"CSVのSHA-256 {backtest['csv_sha256']}")
    st.caption(f"学習多数派は学習区間のラベルだけからクラス{backtest['majority']['predicted_class']}です。"
               "3方式の判断件数は同じです。")
    st.dataframe(
        [{COST_LABELS[name]: backtest["costs"][name] for name in COST_FIELDS}],
        hide_index=True, width="stretch", key="quality_backtest_costs")
    partition = st.selectbox(
        "損益の区間", PARTITIONS, index=2, format_func=lambda value: PARTITION_LABELS[value],
        key="quality_pnl_partition")
    block = next(part for part in backtest["partitions"] if part["partition"] == partition)
    st.dataframe([
        {"方式": METHOD_LABELS[name], "判断件数": item["decision_count"], "取引件数": item["entry_fills"],
         "費用控除後の実現損益": item["realized_pnl_after_costs"], "未決済件数": item["unsettled_count"]}
        for name in BACKTEST_METHODS for item in (block["methods"][name],)
    ], hide_index=True, width="stretch", key=f"quality_backtest_pnl_{partition}")
