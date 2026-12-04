"""Persistent MT5 Trade Journal & AI Win/Loss Memory."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.logger import get_logger

logger = get_logger(__name__)

JOURNAL_PATH = Path("data/paper/mt5_trade_journal.json")
MAX_JOURNAL_ENTRIES = 500


class MT5TradeJournal:
    """Thread-safe JSON-backed trade journal for MT5 live/demo executions."""

    def __init__(self, path: Path = JOURNAL_PATH) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._trades: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            self._trades = []
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._trades = data[-MAX_JOURNAL_ENTRIES:]
        except Exception as exc:
            logger.warning(f"Failed to load MT5 trade journal: {exc}")
            self._trades = []

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(self._trades[-MAX_JOURNAL_ENTRIES:], indent=2),
                encoding="utf-8",
            )
            tmp.replace(self._path)
        except Exception as exc:
            logger.warning(f"Failed to save MT5 trade journal: {exc}")

    @staticmethod
    def _make_key(ticket: int, account_id: Optional[str], login: Optional[int]) -> str:
        acct_part = str(account_id or login or "primary")
        return f"{acct_part}:{int(ticket)}"

    def record_open(
        self,
        ticket: int,
        symbol: str,
        direction: str,
        volume: float,
        entry_price: float,
        sl: float,
        tp: float,
        confidence: float,
        model: str,
        trading_mode: str,
        reason: str,
        account_id: Optional[str] = None,
        account_label: str = "Primary MT5",
        login: Optional[int] = None,
        market_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        key = self._make_key(ticket, account_id, login)
        now = datetime.now(timezone.utc).isoformat()
        entry = {
            "id": key,
            "ticket": int(ticket),
            "account_id": account_id,
            "account_label": account_label,
            "login": int(login) if login else None,
            "symbol": symbol,
            "direction": direction.upper(),
            "volume": float(volume),
            "entry_price": round(float(entry_price), 3),
            "sl": round(float(sl), 3),
            "tp": round(float(tp), 3),
            "confidence": round(float(confidence), 3),
            "model": model,
            "trading_mode": trading_mode,
            "reason": reason[:240],
            "market_context": market_context or {},
            "opened_at": now,
            "status": "OPEN",
            "close_price": None,
            "close_reason": None,
            "profit": None,
            "closed_at": None,
        }
        with self._lock:
            existing = next((t for t in self._trades if t.get("id") == key), None)
            if existing is None:
                self._trades.append(entry)
                if len(self._trades) > MAX_JOURNAL_ENTRIES:
                    self._trades = self._trades[-MAX_JOURNAL_ENTRIES:]
                self._save()
                return dict(entry)
            return dict(existing)

    def record_close(
        self,
        ticket: int,
        profit: float,
        close_price: Optional[float] = None,
        close_reason: str = "AI_CLOSE",
        account_id: Optional[str] = None,
        login: Optional[int] = None,
        closed_at: Optional[str] = None,
    ) -> bool:
        with self._lock:
            target = None
            for t in reversed(self._trades):
                if int(t.get("ticket", 0)) != int(ticket):
                    continue
                if account_id and t.get("account_id") and t.get("account_id") != account_id:
                    continue
                if login and t.get("login") and int(t.get("login")) != int(login):
                    continue
                target = t
                break

            if target is None:
                return False

            if target.get("status") == "CLOSED" and target.get("profit") is not None:
                return False

            target["status"] = "CLOSED"
            target["profit"] = round(float(profit), 2)
            if close_price is not None:
                target["close_price"] = round(float(close_price), 3)
            if close_reason:
                target["close_reason"] = close_reason[:200]
            target["closed_at"] = closed_at or datetime.now(timezone.utc).isoformat()
            self._save()
            return True

    def sync_from_closed_deals(self, deals: List[Dict[str, Any]]) -> int:
        """Update OPEN journal trades with realized P&L from MT5 closed deals."""
        updated = 0
        if not deals:
            return 0
        with self._lock:
            for d in deals:
                pos_id = int(d.get("position_id") or 0)
                if pos_id <= 0:
                    continue
                d_acct = d.get("account_id")
                d_login = d.get("login")
                net_pnl = float(d.get("net_profit") if d.get("net_profit") is not None else d.get("profit", 0.0))

                for t in reversed(self._trades):
                    if int(t.get("ticket", 0)) != pos_id:
                        continue
                    if d_acct and t.get("account_id") and t.get("account_id") != d_acct:
                        continue
                    if d_login and t.get("login") and int(t.get("login")) != int(d_login):
                        continue
                    if t.get("status") != "CLOSED":
                        t["status"] = "CLOSED"
                        t["profit"] = round(net_pnl, 2)
                        if d.get("price"):
                            t["close_price"] = round(float(d["price"]), 3)
                        t["closed_at"] = d.get("closed_at") or datetime.now(timezone.utc).isoformat()
                        if not t.get("close_reason"):
                            t["close_reason"] = d.get("comment") or "MT5 TP/SL/Close"
                        updated += 1
                    break
            if updated > 0:
                self._save()
        return updated

    def get_summary(self, limit: int = 30) -> Dict[str, Any]:
        with self._lock:
            trades = list(self._trades)

        closed = [t for t in trades if t.get("status") == "CLOSED" and t.get("profit") is not None]
        open_trades = [t for t in trades if t.get("status") != "CLOSED"]

        wins = [t for t in closed if float(t["profit"]) > 0]
        losses = [t for t in closed if float(t["profit"]) < 0]
        gross_win = sum(float(t["profit"]) for t in wins)
        gross_loss = abs(sum(float(t["profit"]) for t in losses))
        total_pnl = sum(float(t["profit"]) for t in closed)

        win_rate = round((len(wins) / len(closed)) * 100.0, 1) if closed else 0.0
        profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 0.0)
        avg_win = round(gross_win / len(wins), 2) if wins else 0.0
        avg_loss = round(-gross_loss / len(losses), 2) if losses else 0.0

        recent = list(reversed(trades[-max(1, limit):]))
        return {
            "total_trades": len(trades),
            "closed_trades": len(closed),
            "open_trades": len(open_trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": win_rate,
            "total_pnl": round(total_pnl, 2),
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "recent_trades": recent,
        }

    def build_ai_memory_prompt(self, limit: int = 8) -> str:
        """Build a concise recent win/loss memory block for Gemini's prompt."""
        with self._lock:
            closed = [t for t in self._trades if t.get("status") == "CLOSED" and t.get("profit") is not None]

        if not closed:
            return ""

        sample = closed[-max(1, limit):]
        wins = sum(1 for t in sample if float(t["profit"]) > 0)
        losses = sum(1 for t in sample if float(t["profit"]) < 0)
        net = sum(float(t["profit"]) for t in sample)
        wr = round((wins / len(sample)) * 100.0, 1)

        lines = [
            f"RECENT AI TRADE MEMORY (Last {len(sample)} closed trades: {wins}W / {losses}L, {wr}% WR, Net ${net:+.2f}):"
        ]
        for t in reversed(sample):
            pnl = float(t["profit"])
            tag = "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "BE")
            ctx = t.get("market_context") or {}
            ctx_bits = []
            if ctx.get("m15_trend"):
                ctx_bits.append(f"M15={ctx['m15_trend']}")
            if ctx.get("ema_trend"):
                ctx_bits.append(f"EMA={ctx['ema_trend']}")
            if ctx.get("rsi7") is not None:
                ctx_bits.append(f"RSI7={ctx['rsi7']}")
            if ctx.get("sweep_signal") and ctx.get("sweep_signal") != "NONE":
                ctx_bits.append(f"Sweep={ctx['sweep_signal']}")
            ctx_str = " ".join(ctx_bits)
            reason = (t.get("reason") or "")[:90]
            lines.append(
                f"- {tag} ${pnl:+.2f} | {t.get('direction')} ({t.get('trading_mode', 'scalp')}) {ctx_str} | {reason}"
            )

        # Consecutive loss guard hint
        streak_losses = 0
        for t in reversed(sample):
            if float(t["profit"]) < 0:
                streak_losses += 1
            else:
                break
        if streak_losses >= 2:
            lines.append(
                f"WARNING: Last {streak_losses} trades were LOSSES. Be extra selective — avoid marginal/counter-trend setups and require strong A+ confirmation."
            )
        return "\n".join(lines)


_journal_instance: Optional[MT5TradeJournal] = None


def get_trade_journal() -> MT5TradeJournal:
    global _journal_instance
    if _journal_instance is None:
        _journal_instance = MT5TradeJournal()
    return _journal_instance
