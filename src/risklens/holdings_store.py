"""Gitignored local holdings persistence store for RiskLens.

Design rules:
1. NEVER writes to any tracked / non-gitignored path inside the repository.
   Default path is `<repo_root>/local_data/holdings.local.json` (protected by both
   `local_data/` and `*.local.json` in `.gitignore`).
2. Strictly enforces `DataMode.LOCAL` and rejects `DEMO-*` symbols or `data_mode="demo"`.
3. Atomic writes with restrictive permissions (`0o700` dir, `0o600` file).
4. Reuses `local_loader.load_local_holdings` for validation and restoration so saved
   files are 100% compatible with CLI `--holdings-file`.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Optional, Sequence

from risklens.local_loader import (
    DEFAULT_REPO_ROOT,
    DemoModeMixingError,
    LocalPortfolioBundle,
    UnprotectedLocalDataPathError,
    is_gitignored_local_repo_path,
    load_local_holdings,
)
from risklens.shock import (
    AssetClass,
    DataMode,
    InvalidHoldingError,
    MissingFxRateError,
)

JST = timezone(timedelta(hours=9))
DEFAULT_HOLDINGS_STORE_PATH = DEFAULT_REPO_ROOT / "local_data" / "holdings.local.json"


def ensure_gitignored_store_path(
    path: str | Path,
    *,
    repo_root: Optional[Path] = None,
) -> Path:
    """Resolve `path` and refuse any non-gitignored location inside the repository."""
    resolved = Path(path).expanduser().resolve()
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    try:
        rel = resolved.relative_to(root)
        in_repo = True
    except ValueError:
        rel = None
        in_repo = False

    if in_repo and not is_gitignored_local_repo_path(resolved, root):
        raise UnprotectedLocalDataPathError(
            f"実保有データの誤コミット防止のため、.gitignore 対象外のリポジトリ内パス ({rel}) への保存・参照を拒否しました。"
            "local_data/ 配下または *.local.json のみ使用できます。"
        )
    return resolved


def format_store_path_display(path: Path, *, repo_root: Optional[Path] = None) -> str:
    """Return a clean relative path when inside repo_root, or filename when outside."""
    resolved = path.expanduser().resolve()
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.name


def _infer_asset_class_from_symbol(symbol: str) -> AssetClass:
    upper = symbol.strip().upper()
    if upper in ("JPY", "CASH", "JPY-CASH", "JPY_CASH", "円現金"):
        return AssetClass.JPY_CASH
    if upper.endswith(".T") or upper in ("^N225", "^TOPX", "N225"):
        return AssetClass.JP_EQUITY
    return AssetClass.US_EQUITY


def _now_jst_label() -> str:
    return datetime.now(JST).strftime("%Y-%m-%d %H:%M JST")


def _normalize_holdings_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw_mode = payload.get("data_mode")
    if raw_mode is not None and str(raw_mode).strip().lower() == DataMode.DEMO.value:
        raise DemoModeMixingError("保存データに data_mode='demo' は指定できません。")

    raw_holdings = payload.get("holdings")
    if not isinstance(raw_holdings, Sequence) or isinstance(raw_holdings, (str, bytes)) or not raw_holdings:
        raise InvalidHoldingError("保有銘柄を1件以上入力してください。")

    normalized_rows: list[dict[str, Any]] = []
    seen_symbols: set[str] = set()
    has_us = False

    for idx, item in enumerate(raw_holdings, start=1):
        if not isinstance(item, Mapping):
            raise InvalidHoldingError(f"{idx}行目の保有レコード形式が不正です。")

        symbol = str(item.get("symbol") or item.get("ticker") or "").strip().upper()
        if not symbol:
            raise InvalidHoldingError(f"{idx}行目: ティッカー（銘柄コード）を入力してください。")
        if symbol.startswith("DEMO-"):
            raise DemoModeMixingError(
                f"{idx}行目: 合成デモ専用コード ({symbol}) は実保有として保存できません。"
            )
        if symbol in seen_symbols:
            raise InvalidHoldingError(
                f"{idx}行目: ティッカー {symbol} が重複しています。同一銘柄は合算して1行にしてください。"
            )
        seen_symbols.add(symbol)

        raw_ac = str(item.get("asset_class") or "").strip()
        if raw_ac:
            try:
                asset_class = AssetClass(raw_ac)
            except ValueError as exc:
                raise InvalidHoldingError(
                    f"{idx}行目 ({symbol}): 資産区分が不正です ({raw_ac!r})。"
                ) from exc
        else:
            asset_class = _infer_asset_class_from_symbol(symbol)

        if asset_class == AssetClass.US_EQUITY:
            has_us = True

        currency = "USD" if asset_class == AssetClass.US_EQUITY else "JPY"
        name = str(item.get("name") or "").strip() or symbol

        raw_amount = item.get("market_value_native")
        if raw_amount is None:
            raw_amount = item.get("amount")
        if raw_amount is None or isinstance(raw_amount, bool) or str(raw_amount).strip() == "":
            raise InvalidHoldingError(f"{idx}行目 ({symbol}): 金額を入力してください。")
        try:
            amount_val = float(str(raw_amount).replace(",", "").strip())
        except ValueError as exc:
            raise InvalidHoldingError(f"{idx}行目 ({symbol}): 金額は数値で入力してください。") from exc
        if not math.isfinite(amount_val) or amount_val < 0.0:
            raise InvalidHoldingError(f"{idx}行目 ({symbol}): 金額は0以上の有限値で入力してください。")

        normalized_rows.append(
            {
                "symbol": symbol,
                "name": name,
                "asset_class": asset_class.value,
                "currency": currency,
                "market_value_native": amount_val,
            }
        )

    raw_fx = payload.get("usdjpy")
    usdjpy_val: Optional[float] = None
    if raw_fx not in (None, ""):
        if isinstance(raw_fx, bool):
            raise MissingFxRateError("USD/JPY レートは数値で入力してください。")
        try:
            usdjpy_val = float(str(raw_fx).replace(",", "").strip())
        except ValueError as exc:
            raise MissingFxRateError("USD/JPY レートは数値で入力してください。") from exc
        if not math.isfinite(usdjpy_val) or usdjpy_val < 10.0 or usdjpy_val > 1000.0:
            raise MissingFxRateError(
                f"USD/JPY レートが異常値です ({usdjpy_val})。10〜1000 円の範囲で指定してください。"
            )
    elif has_us:
        raise MissingFxRateError(
            "米国株を含む保有データを保存するには USD/JPY レートの入力が必須です（0で補完しません）。"
        )

    raw_as_of = str(payload.get("valuation_as_of") or "").strip() or _now_jst_label()
    return {
        "data_mode": DataMode.LOCAL.value,
        "valuation_as_of": raw_as_of,
        "usdjpy": usdjpy_val,
        "holdings": normalized_rows,
    }


def save_local_holdings(
    payload: Mapping[str, Any],
    path: str | Path = DEFAULT_HOLDINGS_STORE_PATH,
    *,
    repo_root: Optional[Path] = None,
) -> LocalPortfolioBundle:
    """Validate and atomically persist local holdings to a gitignored JSON file."""
    target = ensure_gitignored_store_path(path, repo_root=repo_root)
    doc = _normalize_holdings_payload(payload)

    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    serialized = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=".holdings-",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp.write(serialized)
            tmp_path = Path(tmp.name)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise

    snap = load_local_holdings(target, repo_root=repo_root, enforce_repo_protection=True)
    return LocalPortfolioBundle(
        holdings_snapshot=snap,
        price_bundle=None,
        effective_usdjpy=snap.usdjpy,
        effective_as_of=snap.valuation_as_of,
        warnings=snap.warnings,
    )


def load_saved_holdings_bundle(
    path: str | Path = DEFAULT_HOLDINGS_STORE_PATH,
    *,
    repo_root: Optional[Path] = None,
) -> Optional[LocalPortfolioBundle]:
    """Restore saved local holdings from disk if present; return None if absent."""
    target = ensure_gitignored_store_path(path, repo_root=repo_root)
    if not target.exists():
        return None
    snap = load_local_holdings(target, repo_root=repo_root, enforce_repo_protection=True)
    return LocalPortfolioBundle(
        holdings_snapshot=snap,
        price_bundle=None,
        effective_usdjpy=snap.usdjpy,
        effective_as_of=snap.valuation_as_of,
        warnings=snap.warnings,
    )


def delete_saved_holdings(
    path: str | Path = DEFAULT_HOLDINGS_STORE_PATH,
    *,
    repo_root: Optional[Path] = None,
) -> bool:
    """Delete the gitignored local holdings file if present. Returns True if deleted."""
    target = ensure_gitignored_store_path(path, repo_root=repo_root)
    if not target.exists():
        return False
    target.unlink()
    return True


def bundle_to_saved_holdings_dict(
    bundle: Optional[LocalPortfolioBundle],
    store_path: Optional[Path],
    *,
    repo_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Serialize current saved holdings state for `GET /api/holdings`."""
    path_display = (
        format_store_path_display(store_path, repo_root=repo_root)
        if store_path is not None
        else None
    )
    if bundle is None:
        return {
            "has_saved_holdings": False,
            "store_path_display": path_display,
            "usdjpy": None,
            "valuation_as_of": None,
            "holdings": [],
        }
    snap = bundle.holdings_snapshot
    return {
        "has_saved_holdings": True,
        "store_path_display": path_display,
        "usdjpy": bundle.effective_usdjpy,
        "valuation_as_of": bundle.effective_as_of,
        "holdings": [
            {
                "symbol": h.symbol,
                "name": h.name,
                "asset_class": h.asset_class.value,
                "currency": h.native_currency,
                "market_value_native": h.market_value_native,
            }
            for h in snap.holdings
        ],
    }
