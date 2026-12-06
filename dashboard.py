"""Launch with: python -m streamlit run dashboard.py -- --run-directory PATH

The page opens on A. B is a fixed sample and does not use this directory.
C reads JSON written by inspect-saved-csv and backtest-saved-csv and does not rerun either command.
"""
import argparse
from pathlib import Path

from project_genesis_v2.dashboard_view import render_dashboard

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--run-directory", default="artifacts/gru-dashboard-demo")
args, _ = parser.parse_known_args()
render_dashboard(Path(__file__).resolve().parent, args.run_directory)
