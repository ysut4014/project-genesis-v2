"""Fixed sample for the operations screen. It never connects, orders, or starts a run."""
from datetime import datetime, timedelta, timezone
import math

JST = timezone(timedelta(hours=9))
SERIES_START = datetime(2001, 2, 6, 13, 56, 39, tzinfo=JST)
SERIES_STEP_SECONDS = 2
SERIES_COUNT = 48
LATEST_PRICE = 149.749
LATEST_SCORE = 0.56
BALANCE_JPY = 1_250_000
DAILY_REALIZED_JPY = 18_420
LOSS_BUDGET_REMAINING_JPY = 50_000
DAILY_LOSS_LIMIT_JPY = 50_000
SAMPLE_UPDATED_AT = "13:42:07"

POSITIONS = (
    {"pair": "USD / JPY", "side": "買い", "lot": "0.30", "entry": "149.820", "pnl_jpy": 8_740},
    {"pair": "EUR / USD", "side": "売り", "lot": "0.20", "entry": "1.08420", "pnl_jpy": -2_150},
    {"pair": "GBP / JPY", "side": "買い", "lot": "0.10", "entry": "191.640", "pnl_jpy": 3_260},
)

INCIDENTS = (
    {"at": "09:42:18", "kind": "警告", "summary": "スプレッドが上限を超過",
     "detail": "USD / JPY · 一時的に発注を見送り"},
    {"at": "08:15:04", "kind": "復旧済み", "summary": "MT5接続が一時切断",
     "detail": "自動再接続に成功"},
)


def yen(value):
    return f"¥{value:,}"


def signed_yen(value):
    if value > 0:
        return f"+¥{value:,}"
    if value < 0:
        return f"−¥{-value:,}"
    return "¥0"


def unrealized_jpy():
    return sum(item["pnl_jpy"] for item in POSITIONS)


def equity_jpy():
    return BALANCE_JPY + unrealized_jpy()


def demo_series():
    """One fixed JST sample. The last quote is the figure shown above the chart."""
    points = []
    for index in range(SERIES_COUNT):
        phase = index / (SERIES_COUNT - 1)
        blend = phase ** 8
        wave_price = 150.0 + 0.55 * math.sin(phase * math.tau * 2)
        wave_score = 0.5 + 0.48 * math.sin(phase * math.tau * 1.5)
        at = SERIES_START + timedelta(seconds=SERIES_STEP_SECONDS * index)
        points.append({"at": at.isoformat(), "clock": at.strftime("%H:%M:%S"),
                       "price": wave_price * (1 - blend) + LATEST_PRICE * blend,
                       "score": wave_score * (1 - blend) + LATEST_SCORE * blend})
    points[-1]["price"] = LATEST_PRICE
    points[-1]["score"] = LATEST_SCORE
    return points


def status_cards():
    return (
        ("運用状態", "停止中", "運用開始待ち"),
        ("新規発注", "発注不可", "停止理由：運用開始待ち"),
        ("接続状態", "接続済み", "サンプル値 · デモ接続（未接続）"),
        ("最終更新時刻", SAMPLE_UPDATED_AT, "サンプル値 · 日本標準時（JST）"),
    )


def fund_cards():
    return (
        ("残高", yen(BALANCE_JPY), "口座通貨：JPY"),
        ("有効証拠金", yen(equity_jpy()), "含み損益を反映"),
        ("当日損益", signed_yen(DAILY_REALIZED_JPY), "本日の確定損益"),
        ("残りの損失予算", yen(LOSS_BUDGET_REMAINING_JPY), f"日次上限 {yen(DAILY_LOSS_LIMIT_JPY)}"),
    )


def position_rows():
    return [{"通貨ペア": item["pair"], "方向": item["side"], "Lot": item["lot"],
             "建値": item["entry"], "含み損益": signed_yen(item["pnl_jpy"])} for item in POSITIONS]


def incident_rows():
    return [{"時刻": item["at"], "区分": item["kind"], "内容": item["summary"], "詳細": item["detail"]}
            for item in INCIDENTS]
