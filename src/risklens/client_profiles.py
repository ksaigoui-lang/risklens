"""Local-only per-customer profile storage outside any Git repository.

Design rules:
- Zero `gs_quant` imports and zero network calls.
- Stores each customer's holdings (CSV-converted JSON), mutual fund benchmark mappings,
  and free-text memos in separate files under `<base_dir>/profiles/<profile_id>/`.
- Refuses ANY storage path inside a Git worktree/repository (following `broker_csv.py`)
  and refuses symlinks or path traversal to prevent accidental commits of real customer data.
- Public repository contains only in-memory synthetic demo factories (`build_synthetic_demo_profiles`).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from risklens.broker_csv import read_broker_csv
from risklens.fund_proxy import Benchmark
from risklens.shock import AssetClass, HoldingInput

SCHEMA_VERSION = 1
DEFAULT_PROFILES_DIR = Path.home() / ".risklens" / "clients"
PAST_DATA_DISCLAIMER = (
    "本分析は過去データに基づく分析であり、将来の成果を保証するものではありません。"
)

_JST = timezone(timedelta(hours=9))
_SAFE_PROFILE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_VALID_BENCHMARK_CURRENCIES = frozenset({"USD", "JPY"})


class ClientProfileError(ValueError):
    """Base error for customer profile validation and storage operations."""


class ProfileStorageSecurityError(ClientProfileError):
    """Raised when a profile storage path violates outside-repo or symlink safety rules."""


class ProfileNotFoundError(ClientProfileError):
    """Raised when the requested customer profile does not exist."""


class InvalidProfileDataError(ClientProfileError):
    """Raised when profile metadata, holdings payload, or fund mapping is invalid."""


def _now_jst_iso() -> str:
    return datetime.now(_JST).strftime("%Y-%m-%d %H:%M:%S JST")


def validate_profile_id(profile_id: str) -> str:
    """Validate that a profile ID is a safe single-segment identifier (no traversal)."""
    if not isinstance(profile_id, str):
        raise InvalidProfileDataError("profile_id は文字列で指定してください。")
    cleaned = profile_id.strip()
    if not cleaned or not _SAFE_PROFILE_ID_RE.match(cleaned):
        raise InvalidProfileDataError(
            f"profile_id は英数字で始まる 1〜64 文字の [A-Za-z0-9_-] のみ許可されています: {profile_id!r}"
        )
    return cleaned


def _has_git_marker(directory: Path) -> bool:
    git_entry = directory / ".git"
    return git_entry.is_file() or git_entry.is_dir() or (git_entry / "HEAD").is_file()


def ensure_outside_git_repo(path: Union[str, Path]) -> Path:
    """Verify `path` is not a symlink and does not lie inside any Git repository.

    Follows the same refusal rule as `broker_csv.save_local_json`: inspects both the
    non-resolved absolute path and the resolved canonical path so symlinks or `..`
    segments pointing into a repository are always rejected.
    """
    raw = Path(path).expanduser()
    if raw.is_symlink():
        raise ProfileStorageSecurityError(
            f"シンボリックリンク先への顧客プロファイル保存は禁止されています: {raw}"
        )

    abs_path = raw.absolute()
    resolved_path = raw.resolve()

    for candidate in (abs_path, resolved_path):
        for ancestor in (candidate, *candidate.parents):
            if _has_git_marker(ancestor):
                raise ProfileStorageSecurityError(
                    f"リポジトリ内への顧客プロファイル保存は禁止されています（検出: {ancestor}）: {raw}"
                )

    return resolved_path


def _ensure_no_symlink_under(base_dir: Path, target: Path) -> None:
    """Reject symlinks on `target` or any intermediate path component under `base_dir`."""
    cur = target
    while True:
        if cur.is_symlink():
            raise ProfileStorageSecurityError(
                f"シンボリックリンク経由の顧客プロファイル操作は禁止されています: {cur}"
            )
        if cur == base_dir or cur.parent == cur:
            break
        cur = cur.parent


def _atomic_write_text(path: Path, text: str, *, mode: int = 0o600) -> None:
    """Atomically write UTF-8 text to `path` with restrictive permissions (default 0o600)."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(parent, 0o700)
    except OSError:
        pass

    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, str(path))
        os.chmod(path, mode)
    except Exception:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, mode: int = 0o600) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"
    _atomic_write_text(path, text, mode=mode)


@dataclass(frozen=True)
class FundMappingEntry:
    """Benchmark proxy mapping for a mutual fund held by a customer."""

    fund_name: str
    benchmark: str
    currency: str = "USD"
    fx_hedged: bool = False

    def __post_init__(self) -> None:
        if not self.fund_name or not self.fund_name.strip():
            raise InvalidProfileDataError("投信マッピングの fund_name が空です。")
        if not self.benchmark or not self.benchmark.strip():
            raise InvalidProfileDataError(
                f"投信 {self.fund_name!r} の benchmark が空です。"
            )
        cur = self.currency.strip().upper()
        if cur not in _VALID_BENCHMARK_CURRENCIES:
            raise InvalidProfileDataError(
                f"投信 {self.fund_name!r} の通貨は USD または JPY のみ対応しています: {self.currency!r}"
            )
        object.__setattr__(self, "fund_name", self.fund_name.strip())
        object.__setattr__(self, "benchmark", self.benchmark.strip())
        object.__setattr__(self, "currency", cur)
        object.__setattr__(self, "fx_hedged", bool(self.fx_hedged))

    def to_benchmark(self) -> Benchmark:
        return Benchmark(
            benchmark=self.benchmark,
            currency=self.currency,
            fx_hedged=self.fx_hedged,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fund_name": self.fund_name,
            "benchmark": self.benchmark,
            "currency": self.currency,
            "fx_hedged": self.fx_hedged,
        }

    @classmethod
    def from_dict(cls, fund_name: str, data: Mapping[str, Any]) -> "FundMappingEntry":
        if not isinstance(data, Mapping):
            raise InvalidProfileDataError(
                f"投信マッピング {fund_name!r} は辞書形式で指定してください。"
            )
        return cls(
            fund_name=str(data.get("fund_name") or fund_name),
            benchmark=str(data.get("benchmark") or ""),
            currency=str(data.get("currency") or "USD"),
            fx_hedged=bool(data.get("fx_hedged", False)),
        )


def _normalize_holdings_data(holdings_data: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(holdings_data, Mapping):
        raise InvalidProfileDataError("holdings_data は辞書形式で指定してください。")
    raw_holdings = holdings_data.get("holdings")
    if not isinstance(raw_holdings, list):
        raise InvalidProfileDataError("holdings_data['holdings'] は配列で指定してください。")
    raw_cash = holdings_data.get("cash_equivalents", [])
    if not isinstance(raw_cash, list):
        raise InvalidProfileDataError("holdings_data['cash_equivalents'] は配列で指定してください。")

    normalized: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "data_mode": str(holdings_data.get("data_mode") or "local"),
        "holdings": [dict(item) for item in raw_holdings],
        "cash_equivalents": [dict(item) for item in raw_cash],
    }
    if holdings_data.get("usdjpy") is not None:
        normalized["usdjpy"] = float(holdings_data["usdjpy"])
    if holdings_data.get("valuation_as_of") is not None:
        normalized["valuation_as_of"] = str(holdings_data["valuation_as_of"])
    if holdings_data.get("broker") is not None:
        normalized["broker"] = str(holdings_data["broker"])
    return normalized


def _normalize_fund_mappings(
    fund_mappings: Optional[Mapping[str, Union[FundMappingEntry, Mapping[str, Any]]]],
) -> dict[str, FundMappingEntry]:
    if not fund_mappings:
        return {}
    out: dict[str, FundMappingEntry] = {}
    for key, val in fund_mappings.items():
        if isinstance(val, FundMappingEntry):
            out[val.fund_name] = val
        elif isinstance(val, Mapping):
            entry = FundMappingEntry.from_dict(str(key), val)
            out[entry.fund_name] = entry
        else:
            raise InvalidProfileDataError(
                f"投信マッピング {key!r} の形式が不正です。"
            )
    return out


def _coerce_asset_class(raw_value: Any, *, currency: Optional[str] = None) -> AssetClass:
    if isinstance(raw_value, AssetClass):
        return raw_value
    text = str(raw_value or "").strip().lower()
    if text in ("us_equity", "us"):
        return AssetClass.US_EQUITY
    if text in ("jp_equity", "jp"):
        return AssetClass.JP_EQUITY
    if text in ("jpy_cash", "cash", "cash_equivalent"):
        return AssetClass.JPY_CASH
    if text == "fund":
        cur = str(currency or "JPY").strip().upper()
        return AssetClass.US_EQUITY if cur == "USD" else AssetClass.JP_EQUITY
    raise InvalidProfileDataError(f"未対応の資産区分です: {raw_value!r}")


@dataclass
class ClientProfile:
    """Isolated portfolio profile for a single customer (holdings + fund mappings + memo)."""

    profile_id: str
    display_name: str
    holdings_data: dict[str, Any]
    fund_mappings: dict[str, FundMappingEntry] = field(default_factory=dict)
    memo: str = ""
    updated_at: str = ""
    is_synthetic: bool = False

    def __post_init__(self) -> None:
        self.profile_id = validate_profile_id(self.profile_id)
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise InvalidProfileDataError("display_name は空にできません。")
        self.display_name = self.display_name.strip()
        self.holdings_data = _normalize_holdings_data(self.holdings_data)
        self.fund_mappings = _normalize_fund_mappings(self.fund_mappings)
        if not isinstance(self.memo, str):
            raise InvalidProfileDataError("memo は文字列で指定してください。")
        if not self.updated_at:
            self.updated_at = _now_jst_iso()
        self.is_synthetic = bool(self.is_synthetic)

    def to_fund_benchmarks(self) -> dict[str, Benchmark]:
        """Convert stored fund mappings into `fund_proxy.Benchmark` objects."""
        return {name: entry.to_benchmark() for name, entry in self.fund_mappings.items()}

    def to_holding_inputs(self, *, usdjpy: Optional[float] = None) -> list[HoldingInput]:
        """Convert CSV-converted JSON or RiskLens JSON holdings into `HoldingInput` list."""
        fx = usdjpy if usdjpy is not None else self.holdings_data.get("usdjpy")
        items = list(self.holdings_data.get("holdings", [])) + list(
            self.holdings_data.get("cash_equivalents", [])
        )
        result: list[HoldingInput] = []
        for idx, raw in enumerate(items, start=1):
            symbol = str(raw.get("symbol") or raw.get("ticker") or f"ASSET-{idx}").strip()
            name = str(raw.get("name") or symbol).strip()
            currency = raw.get("currency")
            ac = _coerce_asset_class(raw.get("asset_class"), currency=currency)

            if "market_value_native" in raw and raw["market_value_native"] is not None:
                native_val = float(raw["market_value_native"])
            elif "market_value_jpy" in raw and raw["market_value_jpy"] is not None:
                jpy_val = float(raw["market_value_jpy"])
                if ac == AssetClass.US_EQUITY:
                    if fx is None or float(fx) <= 0.0:
                        raise InvalidProfileDataError(
                            f"米国株 {symbol!r} の円評価額からドル評価額へ変換するには正の USD/JPY が必要です。"
                        )
                    native_val = jpy_val / float(fx)
                else:
                    native_val = jpy_val
            else:
                raise InvalidProfileDataError(
                    f"保有明細 {symbol!r} に market_value_native または market_value_jpy がありません。"
                )

            result.append(
                HoldingInput(
                    symbol=symbol,
                    name=name,
                    asset_class=ac,
                    market_value_native=native_val,
                )
            )
        return result

    def to_summary_dict(self) -> dict[str, Any]:
        holdings_count = len(self.holdings_data.get("holdings", [])) + len(
            self.holdings_data.get("cash_equivalents", [])
        )
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "holdings_count": holdings_count,
            "fund_mapping_count": len(self.fund_mappings),
            "has_memo": bool(self.memo.strip()),
            "updated_at": self.updated_at,
            "is_synthetic": self.is_synthetic,
        }


class ClientProfileStore:
    """File-backed per-customer profile store guaranteed to stay outside any Git repo."""

    def __init__(self, base_dir: Optional[Union[str, Path]] = None) -> None:
        raw_base = DEFAULT_PROFILES_DIR if base_dir is None else Path(base_dir)
        self._base_dir = ensure_outside_git_repo(raw_base)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    @property
    def _profiles_root(self) -> Path:
        return self._base_dir / "profiles"

    @property
    def _active_file(self) -> Path:
        return self._base_dir / "active.json"

    def _profile_dir(self, profile_id: str) -> Path:
        safe_id = validate_profile_id(profile_id)
        target = self._profiles_root / safe_id
        ensure_outside_git_repo(target)
        _ensure_no_symlink_under(self._base_dir, target)
        return target

    def save_profile(self, profile: ClientProfile) -> Path:
        """Persist holdings JSON, fund mappings JSON, memo text, and profile metadata separately."""
        ensure_outside_git_repo(self._base_dir)
        pdir = self._profile_dir(profile.profile_id)
        pdir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._base_dir, 0o700)
            os.chmod(self._profiles_root, 0o700)
            os.chmod(pdir, 0o700)
        except OSError:
            pass

        updated_at = _now_jst_iso()
        profile.updated_at = updated_at

        meta_path = pdir / "profile.json"
        holdings_path = pdir / "holdings.local.json"
        mappings_path = pdir / "fund_mappings.json"
        memo_path = pdir / "memo.txt"

        for fpath in (meta_path, holdings_path, mappings_path, memo_path):
            _ensure_no_symlink_under(self._base_dir, fpath)

        _atomic_write_json(
            meta_path,
            {
                "schema_version": SCHEMA_VERSION,
                "profile_id": profile.profile_id,
                "display_name": profile.display_name,
                "updated_at": updated_at,
                "is_synthetic": profile.is_synthetic,
                "disclaimer": PAST_DATA_DISCLAIMER,
            },
        )
        _atomic_write_json(holdings_path, profile.holdings_data)
        _atomic_write_json(
            mappings_path,
            {
                "schema_version": SCHEMA_VERSION,
                "mappings": {
                    name: entry.to_dict() for name, entry in profile.fund_mappings.items()
                },
            },
        )
        _atomic_write_text(memo_path, profile.memo)
        return pdir

    def load_profile(self, profile_id: str) -> ClientProfile:
        """Load a single customer profile by ID."""
        pdir = self._profile_dir(profile_id)
        meta_path = pdir / "profile.json"
        holdings_path = pdir / "holdings.local.json"
        mappings_path = pdir / "fund_mappings.json"
        memo_path = pdir / "memo.txt"

        if not meta_path.is_file():
            raise ProfileNotFoundError(f"顧客プロファイルが見つかりません: {profile_id!r}")

        for fpath in (meta_path, holdings_path, mappings_path, memo_path):
            _ensure_no_symlink_under(self._base_dir, fpath)

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            holdings_data = json.loads(holdings_path.read_text(encoding="utf-8"))
            mappings_raw = json.loads(mappings_path.read_text(encoding="utf-8"))
            memo = memo_path.read_text(encoding="utf-8") if memo_path.is_file() else ""
        except (OSError, json.JSONDecodeError) as exc:
            raise InvalidProfileDataError(
                f"顧客プロファイル {profile_id!r} の読み込みに失敗しました: {exc}"
            ) from exc

        mappings_dict = mappings_raw.get("mappings", {}) if isinstance(mappings_raw, Mapping) else {}
        return ClientProfile(
            profile_id=str(meta.get("profile_id") or profile_id),
            display_name=str(meta.get("display_name") or profile_id),
            holdings_data=holdings_data,
            fund_mappings=mappings_dict,
            memo=memo,
            updated_at=str(meta.get("updated_at") or ""),
            is_synthetic=bool(meta.get("is_synthetic", False)),
        )

    def list_profiles(self) -> list[dict[str, Any]]:
        """List summary metadata for all saved customer profiles, sorted by profile_id."""
        if not self._profiles_root.is_dir():
            return []
        summaries: list[dict[str, Any]] = []
        for entry in sorted(self._profiles_root.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if not (entry / "profile.json").is_file():
                continue
            profile = self.load_profile(entry.name)
            summaries.append(profile.to_summary_dict())
        return summaries

    def delete_profile(self, profile_id: str) -> bool:
        """Delete a stored customer profile directory and clear active pointer if matched."""
        pdir = self._profile_dir(profile_id)
        if not pdir.exists():
            return False
        shutil.rmtree(pdir)
        if self.get_active_profile_id() == profile_id:
            self.clear_active_profile()
        return True

    def get_active_profile_id(self) -> Optional[str]:
        """Return currently selected profile ID, or None if none is active."""
        if not self._active_file.is_file():
            return None
        _ensure_no_symlink_under(self._base_dir, self._active_file)
        try:
            data = json.loads(self._active_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        active_id = data.get("active_profile_id")
        if not active_id:
            return None
        return str(active_id)

    def set_active_profile(self, profile_id: str) -> ClientProfile:
        """Switch active customer profile and persist selection outside the repository."""
        profile = self.load_profile(profile_id)
        ensure_outside_git_repo(self._base_dir)
        _ensure_no_symlink_under(self._base_dir, self._active_file)
        _atomic_write_json(
            self._active_file,
            {
                "schema_version": SCHEMA_VERSION,
                "active_profile_id": profile.profile_id,
                "updated_at": _now_jst_iso(),
            },
        )
        return profile

    def clear_active_profile(self) -> None:
        if self._active_file.is_file():
            _ensure_no_symlink_under(self._base_dir, self._active_file)
            self._active_file.unlink()

    def get_active_profile(self) -> Optional[ClientProfile]:
        """Load and return the active customer profile, or None if not set."""
        active_id = self.get_active_profile_id()
        if active_id is None:
            return None
        return self.load_profile(active_id)

    def update_memo(self, profile_id: str, memo: str) -> ClientProfile:
        """Update only the free-text memo of an existing customer profile."""
        if not isinstance(memo, str):
            raise InvalidProfileDataError("memo は文字列で指定してください。")
        profile = self.load_profile(profile_id)
        profile.memo = memo
        self.save_profile(profile)
        return profile

    def update_fund_mappings(
        self,
        profile_id: str,
        fund_mappings: Mapping[str, Union[FundMappingEntry, Mapping[str, Any]]],
    ) -> ClientProfile:
        """Replace mutual fund benchmark mappings of an existing customer profile."""
        profile = self.load_profile(profile_id)
        profile.fund_mappings = _normalize_fund_mappings(fund_mappings)
        self.save_profile(profile)
        return profile

    def import_broker_csv(
        self,
        profile_id: str,
        csv_path: Union[str, Path],
        *,
        display_name: str,
        broker: str = "auto",
        usdjpy: Optional[float] = None,
        fund_mappings: Optional[Mapping[str, Union[FundMappingEntry, Mapping[str, Any]]]] = None,
        memo: str = "",
        is_synthetic: bool = False,
    ) -> ClientProfile:
        """Parse a broker CSV via `broker_csv.read_broker_csv` and save as a customer profile."""
        target_csv = Path(csv_path)
        resolved_broker = broker
        if broker == "auto":
            sbi_res = read_broker_csv(target_csv, broker="sbi")
            rak_res = read_broker_csv(target_csv, broker="rakuten")
            sbi_count = len(sbi_res.holdings) + len(sbi_res.cash_equivalents)
            rak_count = len(rak_res.holdings) + len(rak_res.cash_equivalents)
            if rak_count > sbi_count or (
                rak_count == sbi_count and len(rak_res.warnings) < len(sbi_res.warnings)
            ):
                imported = rak_res
                resolved_broker = "rakuten"
            else:
                imported = sbi_res
                resolved_broker = "sbi"
        else:
            imported = read_broker_csv(target_csv, broker=broker)

        holdings_payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "data_mode": "synthetic_demo" if is_synthetic else "local",
            "broker": resolved_broker,
            "encoding": imported.encoding,
            "holdings": [
                {k: str(v) if not isinstance(v, (str, bool, type(None))) else v for k, v in row.items()}
                for row in imported.holdings
            ],
            "cash_equivalents": [
                {k: str(v) if not isinstance(v, (str, bool, type(None))) else v for k, v in row.items()}
                for row in imported.cash_equivalents
            ],
        }
        if usdjpy is not None:
            holdings_payload["usdjpy"] = float(usdjpy)

        profile = ClientProfile(
            profile_id=profile_id,
            display_name=display_name,
            holdings_data=holdings_payload,
            fund_mappings=_normalize_fund_mappings(fund_mappings),
            memo=memo,
            is_synthetic=is_synthetic,
        )
        self.save_profile(profile)
        return profile


def build_synthetic_demo_profiles() -> tuple[ClientProfile, ClientProfile]:
    """Return two clearly synthetic customer profiles (in-memory) for switching verification.

    These contain strictly fictional numbers and must never be confused with real customer data.
    """
    client_a = ClientProfile(
        profile_id="synthetic-client-a",
        display_name="合成顧客A（架空）",
        holdings_data={
            "data_mode": "synthetic_demo",
            "usdjpy": 150.0,
            "valuation_as_of": "2026-12-28 15:00 JST",
            "holdings": [
                {
                    "symbol": "DEMO-US-TECH",
                    "name": "合成米国ハイテク株",
                    "asset_class": "us_equity",
                    "market_value_native": 5000.0,
                },
                {
                    "symbol": "DEMO-JP-CORE",
                    "name": "合成国内大型株",
                    "asset_class": "jp_equity",
                    "market_value_native": 200000.0,
                },
                {
                    "symbol": "DEMO-CASH",
                    "name": "合成円現金",
                    "asset_class": "jpy_cash",
                    "market_value_native": 50000.0,
                },
            ],
            "cash_equivalents": [],
        },
        fund_mappings={
            "合成S&P500インデックスファンド": FundMappingEntry(
                fund_name="合成S&P500インデックスファンド",
                benchmark="^GSPC",
                currency="USD",
                fx_hedged=False,
            ),
        },
        memo="合成顧客Aメモ（架空）：米国株比率が高めのケースの検証用プロファイル。",
        is_synthetic=True,
    )

    client_b = ClientProfile(
        profile_id="synthetic-client-b",
        display_name="合成顧客B（架空）",
        holdings_data={
            "data_mode": "synthetic_demo",
            "usdjpy": 150.0,
            "valuation_as_of": "2026-12-28 15:00 JST",
            "holdings": [
                {
                    "symbol": "DEMO-US-IDX",
                    "name": "合成米国指数ETF",
                    "asset_class": "us_equity",
                    "market_value_native": 1000.0,
                },
                {
                    "symbol": "DEMO-JP-DIV",
                    "name": "合成国内高配当株",
                    "asset_class": "jp_equity",
                    "market_value_native": 550000.0,
                },
                {
                    "symbol": "DEMO-CASH",
                    "name": "合成円現金",
                    "asset_class": "jpy_cash",
                    "market_value_native": 300000.0,
                },
            ],
            "cash_equivalents": [],
        },
        fund_mappings={
            "合成日経225連動ファンド": FundMappingEntry(
                fund_name="合成日経225連動ファンド",
                benchmark="^N225",
                currency="JPY",
                fx_hedged=False,
            ),
            "合成為替ヘッジ付き米国債ファンド": FundMappingEntry(
                fund_name="合成為替ヘッジ付き米国債ファンド",
                benchmark="AGG",
                currency="USD",
                fx_hedged=True,
            ),
        },
        memo="合成顧客Bメモ（架空）：国内株と円現金の比重が高いケースの検証用プロファイル。",
        is_synthetic=True,
    )

    return client_a, client_b
