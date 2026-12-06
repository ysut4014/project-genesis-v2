"""Read-only view of one inspect-saved-csv JSON file."""
from pathlib import Path

import streamlit as st

from .quality_data import PARTITION_LABELS, QualityDataError, load_quality_report

IDENTITY_FIELDS = (
    ("csv_sha256", "CSVのSHA-256"),
    ("first_bar_start", "先頭の足開始UTC"),
    ("last_bar_start", "末尾の足開始UTC"),
    ("validation_start", "検証開始UTC"),
    ("test_start", "テスト開始UTC"),
)


def recorded(report, key):
    return report[key] if key in report else "未記録"


def render_quality(project_root):
    st.title("データ品質")
    st.caption("inspect-saved-csv が書いたJSONを表示します。CSVの再読込、学習、損益計算、発注は行いません。")
    selected = st.text_input("検査JSON", key="quality_json")
    if not str(selected).strip():
        st.error("missing_file ｜ JSON未指定。inspect-saved-csv の出力ファイルを指定してください。")
        return
    path = Path(selected).expanduser()
    if not path.is_absolute():
        path = Path(project_root) / path
    try:
        report = load_quality_report(path)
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
        return
    if report["missing_fields"]:
        st.dataframe([
            {"UTC日時": row["timestamp"], "空欄の価格項目": "、".join(row["fields"])}
            for row in report["missing_fields"]
        ], hide_index=True, width="stretch", key="quality_missing_fields")
    if report["absent_slots"]:
        st.dataframe([
            {"欠測したM15のUTC日時": stamp} for stamp in report["absent_slots"]
        ], hide_index=True, width="stretch", key="quality_absent_slots")
