"""Isolated MT5 subprocess worker for true parallel multi-account execution."""

from datetime import datetime, timedelta, timezone
import json
import sys
from typing import Any, Dict, List

import MetaTrader5 as mt5


def run_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    task = payload.get("task", "execute")
    init_kwargs: Dict[str, Any] = {"timeout": 5000}
    if payload.get("terminal_path"):
        init_kwargs["path"] = payload["terminal_path"]
    if payload.get("login"):
        init_kwargs["login"] = int(payload["login"])
    if payload.get("password"):
        init_kwargs["password"] = payload["password"]
    if payload.get("server"):
        init_kwargs["server"] = payload["server"]

    if payload.get("terminal_path"):
        # Attach by path first without login/password/server so MT5 does not
        # trigger a re-login that resets Algo Trading (trade_allowed) to False.
        ok = mt5.initialize(path=payload["terminal_path"], timeout=5000)
        if ok and payload.get("login"):
            acct = mt5.account_info()
            if acct is None or int(acct.login) != int(payload["login"]):
                mt5.shutdown()
                ok = mt5.initialize(**init_kwargs)
        elif not ok and len(init_kwargs) > 1:
            ok = mt5.initialize(**init_kwargs)
    else:
        ok = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
    if not ok:
        return {
            "account_id": payload.get("account_id"),
            "account_label": payload.get("account_label", "MT5"),
            "login": payload.get("login"),
            "success": False,
            "error": f"MT5 initialize failed: {mt5.last_error()}",
        }

    try:
        acct = mt5.account_info()
        term = mt5.terminal_info()
        if not acct or not term:
            return {
                "account_id": payload.get("account_id"),
                "account_label": payload.get("account_label", "MT5"),
                "login": payload.get("login"),
                "success": False,
                "error": "Account or terminal info unavailable.",
            }

        risk_cfg = payload.get("risk_config") or {}
        demo_only = bool(risk_cfg.get("demo_only", True))
        if demo_only and acct.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            return {
                "account_id": payload.get("account_id"),
                "account_label": payload.get("account_label", "MT5"),
                "login": acct.login,
                "success": False,
                "error": "BLOCKED BY SAFETY LOCK: Not a Demo account.",
            }

        if task == "execute":
            if not term.trade_allowed:
                return {
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                    "success": False,
                    "error": "Algo Trading is disabled in this MT5 terminal (press Ctrl+E).",
                }

            instrument = str(payload.get("instrument", "XAUUSD")).upper().strip()
            inst_map = {
                "XAUUSD": {
                    "cands": ["XAUUSD", "XAUUSDm", "XAUUSD.a", "XAUUSD.raw", "XAUUSD.pro", "XAUUSD.ecn", "XAUUSDc", "GOLD", "GOLDm"],
                    "kw": ("XAUUSD", "GOLD"),
                    "max_spread": {"scalp": 0.60, "standard": 1.00},
                    "min_sl": 0.20,
                },
                "EURUSD": {
                    "cands": ["EURUSD", "EURUSDm", "EURUSD.a", "EURUSD.raw", "EURUSD.pro", "EURUSD.ecn", "EURUSDc"],
                    "kw": ("EURUSD",),
                    "max_spread": {"scalp": 0.00040, "standard": 0.00060},
                    "min_sl": 0.00020,
                },
                "BTCUSD": {
                    "cands": ["BTCUSD", "BTCUSDm", "BTCUSD.a", "BTCUSD.raw", "BTCUSD.pro", "BTCUSD.ecn", "BTCUSDc"],
                    "kw": ("BTCUSD",),
                    "max_spread": {"scalp": 80.0, "standard": 150.0},
                    "min_sl": 10.0,
                },
            }
            icfg = inst_map.get(instrument, inst_map["XAUUSD"])

            symbol = None
            for cand in icfg["cands"]:
                if mt5.symbol_info(cand) is not None:
                    mt5.symbol_select(cand, True)
                    symbol = cand
                    break
            if not symbol:
                for s in (mt5.symbols_get() or []):
                    if any(k in s.name.upper() for k in icfg["kw"]):
                        mt5.symbol_select(s.name, True)
                        symbol = s.name
                        break
            if not symbol:
                return {
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                    "success": False,
                    "error": f"{instrument} symbol not found.",
                }

            sym = mt5.symbol_info(symbol)
            tick = mt5.symbol_info_tick(symbol)
            if not sym or not tick:
                return {
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                    "success": False,
                    "error": f"No live tick for {symbol}.",
                }

            mode = str(risk_cfg.get("trading_mode", "scalp"))
            spread_usd = round(max(0.0, tick.ask - tick.bid), sym.digits)
            max_allowed_usd = float(icfg["max_spread"]["scalp" if mode == "scalp" else "standard"])
            if spread_usd > max_allowed_usd:
                return {
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                    "success": False,
                    "error": f"{symbol} spread ({spread_usd:.{sym.digits}f}) exceeds max ({max_allowed_usd:.{sym.digits}f}).",
                }

            max_pos = int(risk_cfg.get("max_open_positions", 2))
            open_pos = mt5.positions_get(symbol=symbol) or []
            if len(open_pos) >= max_pos:
                return {
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                    "success": False,
                    "error": f"Already {len(open_pos)}/{max_pos} open positions.",
                }

            direction = str(payload.get("direction", "BUY")).upper().strip()
            sl = float(payload.get("stop_loss", 0.0))
            tp = float(payload.get("take_profit", 0.0))
            confidence = float(payload.get("confidence", 0.75))
            price = tick.ask if direction == "BUY" else tick.bid
            sl_dist = abs(price - sl)

            if sl <= 0 or sl_dist <= float(icfg["min_sl"]):
                return {
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                    "success": False,
                    "error": "Valid Stop Loss is mandatory.",
                }

            conf_scale = min(1.0, max(0.50, (confidence - 0.55) / 0.30))
            capital_base = min(float(acct.balance), float(acct.equity))
            max_risk_pct = float(risk_cfg.get("max_risk_pct", 1.0))
            max_lot = float(risk_cfg.get("max_lot_size", 0.10))
            target_risk_usd = capital_base * ((max_risk_pct * conf_scale) / 100.0)
            contract_size = sym.trade_contract_size or 100.0
            raw_lots = target_risk_usd / (sl_dist * contract_size)
            step = sym.volume_step or 0.01
            clamped = max(sym.volume_min, min(raw_lots, max_lot, sym.volume_max))
            lots = max(sym.volume_min, min(round(round(clamped / step) * step, 2), max_lot))

            order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
            max_margin = float(acct.margin_free) * 0.80
            while lots > sym.volume_min:
                req_margin = mt5.order_calc_margin(order_type, symbol, lots, price)
                if req_margin is None or req_margin <= max_margin:
                    break
                lots = round(max(sym.volume_min, lots - step), 2)

            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": float(lots),
                "type": order_type,
                "price": float(round(price, sym.digits)),
                "sl": float(round(sl, sym.digits)),
                "tp": float(round(tp, sym.digits)),
                "deviation": 20,
                "magic": int(risk_cfg.get("magic_number", 20261204)),
                "comment": str(payload.get("comment", "Gemini AI"))[:31],
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                req["type_filling"] = mt5.ORDER_FILLING_FOK
                res = mt5.order_send(req)

            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                return {
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                    "success": False,
                    "error": f"Order rejected ({res.retcode if res else mt5.last_error()}): {res.comment if res else ''}",
                }

            return {
                "account_id": payload.get("account_id"),
                "account_label": payload.get("account_label", "MT5"),
                "login": acct.login,
                "balance": round(float(acct.balance), 2),
                "trade_mode": "DEMO" if acct.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO else "REAL",
                "success": True,
                "ticket": res.order,
                "symbol": symbol,
                "direction": direction,
                "volume": lots,
                "price": res.price,
                "sl": round(sl, sym.digits),
                "tp": round(tp, sym.digits),
            }

        elif task == "positions":
            positions_raw = mt5.positions_get() or []
            positions: List[Dict[str, Any]] = []
            for pos in positions_raw:
                positions.append({
                    "ticket": pos.ticket,
                    "symbol": pos.symbol,
                    "type": "BUY" if pos.type == mt5.ORDER_TYPE_BUY else "SELL",
                    "volume": pos.volume,
                    "price_open": pos.price_open,
                    "price_current": pos.price_current,
                    "sl": pos.sl,
                    "tp": pos.tp,
                    "profit": round(pos.profit, 2),
                    "magic": pos.magic,
                    "comment": pos.comment,
                    "time": datetime.fromtimestamp(pos.time, tz=timezone.utc).isoformat(),
                    "account_id": payload.get("account_id"),
                    "account_label": payload.get("account_label", "MT5"),
                    "login": acct.login,
                })
            return {
                "success": True,
                "account_id": payload.get("account_id"),
                "login": acct.login,
                "balance": round(float(acct.balance), 2),
                "equity": round(float(acct.equity), 2),
                "trade_mode": "DEMO" if acct.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO else "REAL",
                "positions": positions,
            }

        elif task == "close":
            ticket = int(payload.get("ticket", 0))
            pos_list = mt5.positions_get(ticket=ticket)
            if not pos_list:
                return {"success": False, "error": f"Position #{ticket} not found."}
            pos = pos_list[0]
            tick = mt5.symbol_info_tick(pos.symbol)
            if not tick:
                return {"success": False, "error": f"No live tick for {pos.symbol}."}
            close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
            close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
            req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": pos.symbol,
                "volume": pos.volume,
                "type": close_type,
                "position": pos.ticket,
                "price": close_price,
                "deviation": 20,
                "magic": int(risk_cfg.get("magic_number", 20261204)),
                "comment": "Close via Gemini AI",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                req["type_filling"] = mt5.ORDER_FILLING_FOK
                res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                return {"success": False, "error": f"Close failed: {res.comment if res else mt5.last_error()}"}
            return {"success": True, "ticket": ticket, "closed_price": res.price}

        elif task == "modify_sl":
            ticket = int(payload.get("ticket", 0))
            new_sl = float(payload.get("sl", 0.0))
            pos_list = mt5.positions_get(ticket=ticket)
            if not pos_list:
                return {"success": False, "error": f"Position #{ticket} not found."}
            pos = pos_list[0]
            sym = mt5.symbol_info(pos.symbol)
            digits = sym.digits if sym else 2
            req = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": pos.symbol,
                "position": pos.ticket,
                "sl": float(round(new_sl, digits)),
                "tp": float(round(pos.tp, digits)),
            }
            res = mt5.order_send(req)
            if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
                return {"success": False, "error": f"SL modify failed: {res.comment if res else mt5.last_error()}"}
            return {"success": True, "ticket": ticket, "new_sl": round(new_sl, digits)}

        elif task == "deals":
            hours = int(payload.get("hours", 24))
            to_dt = datetime.now(timezone.utc) + timedelta(hours=1)
            from_dt = datetime.now(timezone.utc) - timedelta(hours=max(1, hours))
            raw_deals = mt5.history_deals_get(from_dt, to_dt) or []
            out_entries = {mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_OUT_BY}
            deals: List[Dict[str, Any]] = []
            for d in raw_deals:
                if getattr(d, "entry", -1) not in out_entries:
                    continue
                net_pnl = float(d.profit) + float(getattr(d, "commission", 0.0)) + float(getattr(d, "swap", 0.0))
                deals.append({
                    "deal_ticket": int(d.ticket),
                    "position_id": int(d.position_id),
                    "symbol": d.symbol,
                    "price": round(float(d.price), 3),
                    "profit": round(float(d.profit), 2),
                    "net_profit": round(net_pnl, 2),
                    "comment": d.comment or "",
                    "closed_at": datetime.fromtimestamp(d.time, tz=timezone.utc).isoformat(),
                    "account_id": payload.get("account_id"),
                    "login": acct.login,
                })
            return {"success": True, "deals": deals}

        return {"success": False, "error": f"Unknown task {task}"}
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    raw = sys.stdin.read()
    data = json.loads(raw)
    out = run_worker(data)
    print(json.dumps(out))
