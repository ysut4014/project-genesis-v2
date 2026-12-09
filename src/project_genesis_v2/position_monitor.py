"""Read and validate an optional snapshot of the MT5 demo account's open positions."""
from decimal import Decimal

from .dashboard_data import number, require

SIDES = ("BUY", "SELL")
ERRORS = ("positions_get_failed", "invalid_positions")


def _valid_book(book):
    if type(book) is not dict:
        return False
    currency, digits, rows = book.get("currency"), book.get("digits"), book.get("positions")
    if (type(currency) is not str or not currency.isascii() or not currency.isalnum()
            or not 1 <= len(currency) <= 12 or type(digits) is not int or not 0 <= digits <= 8
            or type(rows) is not list):
        return False
    tickets = set()
    for row in rows:
        if type(row) is not dict:
            return False
        ticket, symbol = row.get("ticket"), row.get("symbol")
        if (type(ticket) is not int or ticket <= 0 or ticket in tickets
                or type(symbol) is not str or not symbol.strip() or len(symbol) > 64
                or row.get("side") not in SIDES
                or any(not number(row.get(key)) or row[key] <= 0
                       for key in ("volume", "price_open", "price_current"))
                or not number(row.get("profit"))):
            return False
        tickets.add(ticket)
    return True


def read_position_book(mt5, account):
    positions = mt5.positions_get()
    if positions is None:
        return {"position_error": "positions_get_failed"}
    side = {mt5.POSITION_TYPE_BUY: "BUY", mt5.POSITION_TYPE_SELL: "SELL"}
    try:
        rows = [
            {"ticket": p.ticket, "symbol": p.symbol, "side": side[p.type], "volume": p.volume,
             "price_open": p.price_open, "price_current": p.price_current, "profit": p.profit}
            for p in positions
        ]
        book = {"currency": account.currency, "digits": account.currency_digits, "positions": rows}
    except (AttributeError, KeyError, TypeError):
        return {"position_error": "invalid_positions"}
    if not _valid_book(book):
        return {"position_error": "invalid_positions"}
    rows.sort(key=lambda row: row["ticket"])
    return {"position_book": book}


def load_position_book(snapshot):
    if "position_error" in snapshot:
        require(snapshot["position_error"] in ERRORS and "position_book" not in snapshot,
                "ポジション取得エラー")
    elif "position_book" in snapshot:
        require(_valid_book(snapshot["position_book"]), "保有ポジション")


def totals(rows):
    profit = Decimal(0)
    volumes = {}
    for row in rows:
        profit += Decimal(str(row["profit"]))
        by_side = volumes.setdefault(row["symbol"], dict.fromkeys(SIDES, Decimal(0)))
        by_side[row["side"]] += Decimal(str(row["volume"]))
    return profit, volumes
