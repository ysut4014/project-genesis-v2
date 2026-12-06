from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from project_genesis_v2.dashboard_view import SCREEN_A, SCREEN_B
from project_genesis_v2.operations_demo import (demo_series, equity_jpy, fund_cards, incident_rows,
                                                position_rows, status_cards, unrealized_jpy)
from project_genesis_v2.operations_view import operations_chart

APP = Path(__file__).resolve().parents[1] / "dashboard.py"


@pytest.fixture(scope="module")
def generated_run(tmp_path_factory):
    parent = tmp_path_factory.mktemp("operations-cli")
    output = parent / "generated"
    child = subprocess.run([sys.executable, "-m", "project_genesis_v2", "--output-directory", str(output)],
                           cwd=parent, capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout + child.stderr
    return output


def test_sample_matches_the_operations_rough_and_stays_fixed():
    points = demo_series()
    times = [datetime.fromisoformat(point["at"]) for point in points]
    assert times[0].strftime("%H:%M:%S") == "13:56:39"
    assert times[-1].strftime("%H:%M:%S") == "13:58:13"
    assert "13:57:25" in [point["clock"] for point in points]
    assert all((later - earlier).total_seconds() == 2 for earlier, later in zip(times, times[1:]))
    assert all(point["at"].endswith("+09:00") for point in points)
    assert points[-1]["price"] == 149.749 and points[-1]["score"] == 0.56
    assert 149.4 < min(point["price"] for point in points) and max(point["price"] for point in points) < 150.6
    assert unrealized_jpy() == 9_850 and equity_jpy() == 1_259_850
    assert [row["通貨ペア"] for row in position_rows()] == ["USD / JPY", "EUR / USD", "GBP / JPY"]
    assert position_rows()[1]["含み損益"] == "−¥2,150"
    assert [card[1] for card in fund_cards()] == ["¥1,250,000", "¥1,259,850", "+¥18,420", "¥50,000"]
    assert [card[:2] for card in status_cards()] == [
        ("運用状態", "停止中"), ("新規発注", "発注不可"), ("接続状態", "接続済み"), ("最終更新時刻", "13:42:07")]
    assert status_cards()[2][2] == "サンプル値 · デモ接続（未接続）"
    assert status_cards()[3][2] == "サンプル値 · 日本標準時（JST）"
    assert [row["区分"] for row in incident_rows()] == ["警告", "復旧済み"]
    spec = operations_chart(points).to_dict()
    assert spec["resolve"]["scale"]["x"] == "shared"
    assert spec["vconcat"][0]["encoding"]["x"]["axis"]["format"] == "%H:%M:%S"
    assert spec["vconcat"][0]["encoding"]["x"]["scale"]["domain"] == [points[0]["at"], points[-1]["at"]]
    score = spec["vconcat"][1]["layer"][0]
    assert score["encoding"]["x"]["scale"]["domain"] == [points[0]["at"], points[-1]["at"]]
    assert spec["vconcat"][1]["layer"][1]["encoding"]["y"]["field"] == "threshold"


def test_screen_opens_on_dashboard_and_operations_is_a_sample(generated_run):
    before = {p.relative_to(generated_run).as_posix(): p.read_bytes()
              for p in generated_run.rglob("*") if p.is_file()}
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    app.text_input(key="run_directory").set_value(str(generated_run)).run()
    assert not app.exception and not app.error
    assert app.radio(key="screen").value == SCREEN_A
    assert app.title[0].value == "Project Genesis V2"
    assert app.metric[1].value == "145" and app.metric[2].value == "161"
    app.selectbox(key="partition").set_value("validation").run()

    app.radio(key="screen").set_value(SCREEN_B).run()
    assert not app.exception and not app.error
    assert app.title[0].value == "稼働状況"
    assert "デモ表示" in " ".join(item.value for item in app.markdown)
    assert [item.value for item in app.subheader] == ["価格とGRUスコア", "資金状況", "保有ポジション 3 件", "異常履歴"]
    labels = [(item.label, item.value) for item in app.metric]
    assert labels[:4] == [(label, value) for label, value, _note in status_cards()]
    assert labels[4] == ("人工価格", "149.749") and labels[5] == ("上昇スコア（GRU）", "0.56")
    assert labels[6:] == [(label, value) for label, value, _note in fund_cards()]
    assert app.dataframe[0].value.to_dict("records") == position_rows()
    assert app.dataframe[1].value.to_dict("records") == incident_rows()
    assert len(app.get("vega_lite_chart")) == 1
    captions = " ".join(item.value for item in app.caption)
    assert "デモ表示" in captions and "サンプルデータのみ" in captions
    assert "サンプル値 · デモ接続（未接続）" in captions
    assert "サンプル値 · 日本標準時（JST）" in captions
    assert "MT5への接続、発注、運用の開始・停止は行いません" in captions
    assert "自動更新はしていません" in captions and "合計 +¥9,850" in captions
    assert app.button == []
    assert {p.relative_to(generated_run).as_posix(): p.read_bytes()
            for p in generated_run.rglob("*") if p.is_file()} == before

    app.radio(key="screen").set_value(SCREEN_A).run()
    assert not app.exception and not app.error
    assert app.title[0].value == "Project Genesis V2"
    assert app.text_input(key="run_directory").value == str(generated_run)
    assert app.selectbox(key="partition").value == "validation"
    report = json.loads((generated_run / "report.json").read_text(encoding="utf-8"))
    part = next(item for item in report["partitions"] if item["partition"] == "validation")
    pnl = next(item for item in report["offline_pnl"]["partitions"] if item["partition"] == "validation")
    assert app.metric[1].value == str(part["labeled_windows"])
    assert app.metric[2].value == str(pnl["decision_count"])
    assert any("オフライン損益比較" in item.value for item in app.subheader)


def test_operations_sample_ignores_a_bad_run_directory(tmp_path):
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.text_input(key="run_directory").set_value(str(tmp_path / "missing")).run()
    assert app.error and app.radio(key="screen").value == SCREEN_A
    app.radio(key="screen").set_value(SCREEN_B).run()
    assert not app.exception and not app.error
    assert app.title[0].value == "稼働状況"
    assert app.metric[0].value == "停止中" and app.metric[1].value == "発注不可"
    assert len(app.dataframe) == 2 and app.button == []


def test_operations_screen_does_not_import_a_broker(generated_run, tmp_path):
    code = '''
import importlib.abc,sys
class ReadOnly(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','fx_trader','MetaTrader5'):
            raise AssertionError('training or broker runtime imported by viewer')
sys.meta_path.insert(0,ReadOnly())
from streamlit.testing.v1 import AppTest
a=AppTest.from_file(sys.argv[1],default_timeout=25).run()
a.text_input(key='run_directory').set_value(sys.argv[2]).run()
a.radio(key='screen').set_value('B・稼働状況').run()
assert not a.exception and not a.error
assert a.title[0].value=='稼働状況' and a.button==[]
assert not any(n in sys.modules for n in ('torch','fx_trader','MetaTrader5'))
print('operations_sample_passed')
'''
    child = subprocess.run([sys.executable, "-c", code, str(APP), str(generated_run)], cwd=tmp_path,
                           capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout + child.stderr
    assert "operations_sample_passed" in child.stdout
