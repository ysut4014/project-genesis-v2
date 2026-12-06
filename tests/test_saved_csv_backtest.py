import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from project_genesis_v2.comparison import fit_majority, momentum_class
from project_genesis_v2.data import make_windows, split_m15
from project_genesis_v2.saved_csv import COLUMNS, inspect_saved_csv_file
from project_genesis_v2.saved_csv_backtest import (
    LABEL_HORIZON, METHODS, WINDOW_SIZE, evaluate_saved_csv,
)
from project_genesis_v2.trading import (
    COMMISSION_PER_FILL, HOLD_BARS, QUANTITY, SLIPPAGE, SPREAD, settled_cost, simulate_partition,
)
import project_genesis_v2.comparison as comparison_module
import project_genesis_v2.saved_csv as saved_csv
import project_genesis_v2.saved_csv_backtest as backtest_module


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def cells(bar):
    return [bar.timestamp.isoformat(), bar.open, bar.high, bar.low, bar.close]


def backtest_command(csv_path, report_path):
    return subprocess.run(
        [sys.executable, "-m", "project_genesis_v2", "backtest-saved-csv",
         "--csv", str(csv_path), "--report", str(report_path)],
        capture_output=True, text=True, timeout=30)


def existing_blocks(bars, validation_start, test_start):
    partitions = split_m15(bars, validation_start=validation_start, test_start=test_start)
    majority = fit_majority(partitions[0])
    blocks = []
    for part in partitions:
        windows = make_windows(part)
        anchors = tuple(window.anchor for window in windows.windows)
        decisions = {
            "train_majority": tuple((anchor, majority["predicted_class"]) for anchor in anchors),
            "momentum": tuple((window.anchor, momentum_class(window)) for window in windows.windows),
            "no_trade": tuple((anchor, 0) for anchor in anchors),
        }
        simulated = {name: simulate_partition(part, rows) for name, rows in decisions.items()}
        assert len({item["decision_anchors"] for item in simulated.values()}) == 1
        blocks.append((part, windows, simulated))
    return majority, blocks


def test_saved_csv_backtest_matches_existing_pnl(bars, tmp_path, monkeypatch):
    rows = [cells(bar) for bar in bars]
    csv_path = tmp_path / "bars.csv"
    write_csv(csv_path, rows)
    validation_start, test_start = bars[128].timestamp, bars[400].timestamp
    report = inspect_saved_csv_file(
        csv_path, price_type="ask", source="artificial_csv_fixture",
        validation_start=validation_start, test_start=test_start)
    report["validation_start"] = validation_start.strftime("%Y-%m-%dT%H:%M:%SZ")
    report["test_start"] = test_start.strftime("%Y-%m-%dT%H:%M:%SZ")
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    raw = csv_path.read_bytes()
    saved = saved_csv._saved_from_csv_bytes(raw, price_type="ask", source="artificial_csv_fixture")
    majority, blocks = existing_blocks(saved.bars, validation_start, test_start)
    default = split_m15(saved.bars, validation_start=bars[192].timestamp, test_start=bars[384].timestamp)

    labeled = []
    real_labels = comparison_module.label_windows

    def track_labels(partition, batch, horizon=16):
        labeled.append((partition.name, horizon))
        return real_labels(partition, batch, horizon)

    reads = {"csv": 0}
    real_read = Path.read_bytes

    def counted(self):
        if self == csv_path:
            reads["csv"] += 1
        return real_read(self)

    parsed = {"raw": None}
    real_parse = saved_csv._saved_from_csv_bytes

    def once(payload, **kwargs):
        parsed["raw"] = payload
        return real_parse(payload, **kwargs)

    monkeypatch.setattr(comparison_module, "label_windows", track_labels)
    monkeypatch.setattr(Path, "read_bytes", counted)
    monkeypatch.setattr(backtest_module, "_saved_from_csv_bytes", once)

    result = evaluate_saved_csv(csv_path, report_path)

    assert reads["csv"] == 1
    assert parsed["raw"] == raw
    assert (WINDOW_SIZE, LABEL_HORIZON) == (32, 16)
    assert labeled == [("train", 16)]
    assert result["csv_sha256"] == hashlib.sha256(raw).hexdigest() == report["csv_sha256"]
    assert result["price_type"] == "ask"
    assert result["validation_start"] == validation_start.isoformat()
    assert result["test_start"] == test_start.isoformat()
    assert result["validation_start"].endswith("+00:00")
    assert result["costs"] == {
        "quantity": QUANTITY, "spread": SPREAD, "slippage": SLIPPAGE,
        "commission_per_fill": COMMISSION_PER_FILL, "hold_bars": HOLD_BARS,
        "round_trip_cost": settled_cost(),
    }
    assert result["majority"] == {key: majority[key] for key in (
        "fit_partition", "class_counts", "labeled_count", "predicted_class", "tie_class")}
    assert result["majority"]["fit_partition"] == "train"
    assert result["methods"] == list(METHODS)
    assert [len(windows.windows) for _part, windows, _simulated in blocks] != [
        len(make_windows(part).windows) for part in default]
    momentum_classes = []
    for (part, windows, simulated), block in zip(blocks, result["partitions"]):
        assert block["partition"] == part.name
        counts = {name: block["methods"][name]["decision_count"] for name in METHODS}
        assert len(set(counts.values())) == 1
        assert counts["train_majority"] == len(windows.windows)
        for name in METHODS:
            summary = block["methods"][name]
            assert summary["decision_count"] == simulated[name]["decision_count"]
            assert summary["entry_fills"] == simulated[name]["entry_fills"]
            assert summary["realized_pnl_after_costs"] == simulated[name]["realized_pnl_after_costs"]
            assert summary["unsettled_count"] == simulated[name]["unsettled_count"]
        assert block["methods"]["no_trade"]["entry_fills"] == 0
        assert block["methods"]["no_trade"]["unsettled_count"] == 0
        assert block["methods"]["no_trade"]["realized_pnl_after_costs"] == 0
        momentum_classes.extend(momentum_class(window) for window in windows.windows)
    assert 0 in momentum_classes and 1 in momentum_classes

    child = backtest_command(csv_path, report_path)
    assert child.returncode == 0, child.stderr
    assert child.stderr == ""
    assert json.loads(child.stdout) == result


def test_changed_csv_stops_before_evaluation(bars, tmp_path, monkeypatch):
    rows = [cells(bar) for bar in bars]
    csv_path = tmp_path / "bars.csv"
    write_csv(csv_path, rows)
    report = inspect_saved_csv_file(
        csv_path, price_type="bid", source="artificial_csv_fixture",
        validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    changed_rows = [list(row) for row in rows]
    _stamp, _open, high, low, close = changed_rows[80]
    changed_rows[80][4] = (low + close) / 2 if low < close else (close + high) / 2
    changed = tmp_path / "changed.csv"
    write_csv(changed, changed_rows)
    assert changed.read_bytes() != csv_path.read_bytes()

    def evaluated(*_args, **_kwargs):
        raise AssertionError("evaluated")

    monkeypatch.setattr(backtest_module, "_saved_from_csv_bytes", evaluated)
    monkeypatch.setattr(backtest_module, "fit_majority", evaluated)
    monkeypatch.setattr(backtest_module, "simulate_partition", evaluated)
    monkeypatch.setattr(backtest_module, "make_windows", evaluated)

    with pytest.raises(ValueError, match="^csv_sha256_mismatch$"):
        evaluate_saved_csv(changed, report_path)
    newline_only = tmp_path / "newlines.csv"
    newline_only.write_bytes(csv_path.read_bytes().replace(b"\r\n", b"\n"))
    assert newline_only.read_bytes() != csv_path.read_bytes()
    with pytest.raises(ValueError, match="^csv_sha256_mismatch$"):
        evaluate_saved_csv(newline_only, report_path)
    mismatch = backtest_command(changed, report_path)
    assert mismatch.returncode == 1 and mismatch.stdout == ""
    assert json.loads(mismatch.stderr) == {"error": "csv_sha256_mismatch"}

    older = dict(report)
    older.pop("csv_sha256")
    old_path = tmp_path / "old.json"
    old_path.write_text(json.dumps(older), encoding="utf-8")
    with pytest.raises(ValueError, match="^csv_sha256_unrecorded$"):
        evaluate_saved_csv(csv_path, old_path)

    missing_price = dict(report)
    missing_price.pop("price_type")
    missing_price_path = tmp_path / "missing-price.json"
    missing_price_path.write_text(json.dumps(missing_price), encoding="utf-8")
    with pytest.raises(ValueError, match="^price_type_unrecorded$"):
        evaluate_saved_csv(csv_path, missing_price_path)

    missing_bound = dict(report)
    missing_bound.pop("validation_start")
    missing_bound_path = tmp_path / "missing-bound.json"
    missing_bound_path.write_text(json.dumps(missing_bound), encoding="utf-8")
    with pytest.raises(ValueError, match="^validation_start_unrecorded$"):
        evaluate_saved_csv(csv_path, missing_bound_path)


def test_backtest_command_does_not_import_gru(bars, tmp_path):
    csv_path = tmp_path / "bars.csv"
    write_csv(csv_path, [cells(bar) for bar in bars])
    report = inspect_saved_csv_file(
        csv_path, price_type="bid", source="artificial_csv_fixture",
        validation_start=bars[192].timestamp, test_start=bars[384].timestamp)
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    script = tmp_path / "guard.py"
    script.write_text(
        "import json, sys, runpy\n"
        "sys.argv = ['project_genesis_v2', 'backtest-saved-csv', '--csv', sys.argv[1],\n"
        "            '--report', sys.argv[2]]\n"
        "try:\n"
        "    runpy.run_module('project_genesis_v2', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        "else:\n"
        "    code = None\n"
        "forbidden = sorted(name for name in sys.modules if name == 'torch'\n"
        "                   or name.startswith('project_genesis_v2.learning')\n"
        "                   or name.startswith('project_genesis_v2.pipeline'))\n"
        "loaded = sorted(name for name in sys.modules if name in (\n"
        "    'project_genesis_v2.trading', 'project_genesis_v2.comparison',\n"
        "    'project_genesis_v2.saved_csv_backtest'))\n"
        "print(json.dumps({'exit': code, 'forbidden': forbidden, 'loaded': loaded}), file=sys.stderr)\n",
        encoding="utf-8")
    child = subprocess.run([sys.executable, str(script), str(csv_path), str(report_path)],
                           capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout)["csv_sha256"] == report["csv_sha256"]
    assert json.loads(child.stderr) == {
        "exit": 0,
        "forbidden": [],
        "loaded": [
            "project_genesis_v2.comparison",
            "project_genesis_v2.saved_csv_backtest",
            "project_genesis_v2.trading",
        ],
    }
