"""Offline holdings import. Only recognized fields enter the result, never raw rows."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from risklens.shock import AssetClass

KINDS = {
    "国内株式": "jp", "日本株": "jp", "国内株": "jp", "株式": "jp",
    "米国株式": "us", "米国株": "us", "投資信託": "fund", "投信": "fund",
}
CURRENCIES = {"円": "JPY", "日本円": "JPY", "JPY": "JPY", "米ドル": "USD", "USD": "USD"}
ALIASES = {
    "kind": ("商品区分", "商品種別", "資産区分", "商品", "種類"),
    "code": ("銘柄コード", "コード", "ティッカー", "ティッカーシンボル", "シンボル"),
    "combined": ("銘柄(コード)", "銘柄コード・銘柄名", "銘柄(ティッカー)"),
    "name": ("銘柄名", "銘柄", "ファンド名"),
    "qty": ("保有数量", "数量", "保有株数", "保有口数", "数量(株)", "保有数量(株)", "保有株数(株)"),
    "cost": ("取得単価", "平均取得価額", "平均取得単価", "取得価格"),
    "price": ("現在値", "現在価格", "基準価額", "時価"),
    "value": ("評価額", "時価評価額", "評価金額", "外貨建評価額"),
    "currency": ("通貨", "通貨単位", "評価通貨"),
}
FIELDS = {label: key for key, labels in ALIASES.items() for label in labels}


@dataclass(frozen=True)
class WarningRow:
    line: int
    reason: str


@dataclass(repr=False)
class ImportResult:
    encoding: str
    holdings: list[dict] = field(default_factory=list)
    cash_equivalents: list[dict] = field(default_factory=list)
    warnings: list[WarningRow] = field(default_factory=list)
    declared: dict = field(default_factory=dict)

    def totals(self):
        totals = {}
        for item in self.holdings + self.cash_equivalents:
            cur = item["currency"]
            totals[cur] = totals.get(cur, Decimal(0)) + item["market_value_native"]
        return totals


class _Invalid(ValueError):
    """Only use fixed safe messages, never input text."""


def _amount(text, label):
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", text):
        raise _Invalid(label + "が空欄または数値形式不正")
    return Decimal(text.replace(",", ""))


def _header(row):
    fields = []
    for text in row:
        label, _, unit = text.partition("(")
        if text in FIELDS:
            fields.append((FIELDS[text], None))
        elif label in FIELDS and unit.endswith(")") and unit[:-1] in CURRENCIES:
            fields.append((FIELDS[label], CURRENCIES[unit[:-1]]))
        else:
            fields.append((None, None))
    return fields


def _convert(row, columns, section, line):
    if len(row) != len(columns):
        raise _Invalid("列数がヘッダーと不一致")
    data = {}
    units = set()
    for (field_name, unit), value in zip(columns, row):
        if not field_name:
            continue
        if field_name in data:
            raise _Invalid("同一項目の列が複数存在")
        data[field_name] = value
        if unit:
            units.add(unit)
    kind = KINDS.get(data["kind"]) if "kind" in data else section
    if section == "unsupported":
        raise _Invalid("未対応のセクション")
    if section and kind != section:
        raise _Invalid("商品区分がセクションと不一致")
    if "currency" in data:
        units.add(CURRENCIES.get(data["currency"].upper()))
    code, name = data.get("code", ""), data.get("name", "")
    if "combined" in data and kind != "fund":
        if "code" in data or "name" in data:
            raise _Invalid("銘柄列の指定が重複")
        combined = data["combined"]
        match = re.fullmatch(r"(.+?)\s*\(([A-Za-z0-9.-]+)\)", combined)
        if match:
            name, code = match.groups()
        else:
            parts = combined.split(maxsplit=1)
            if len(parts) != 2:
                raise _Invalid("銘柄コードと銘柄名を分離できません")
            code, name = parts
    code = code.upper()
    jp = re.fullmatch(r"[0-9][0-9A-Z][0-9][0-9A-Z](?:\.T)?", code)
    us = re.fullmatch(r"[A-Z]{1,6}(?:[.-][A-Z])?", code)
    if not kind and "kind" not in data:
        if jp:
            kind = "jp"
        elif us and units == {"USD"}:
            kind = "us"
    if not kind:
        raise _Invalid("商品区分が未対応または不明")
    currency = "USD" if kind == "us" else "JPY"
    if units and units != {currency}:
        raise _Invalid("通貨が未対応・空欄または商品区分と不一致")
    value = _amount(data.get("value", ""), "評価額")
    if kind == "fund":
        return dict(symbol=f"FUND-CASH-{line}", name=name or data.get("combined") or "投信相当額",
                    asset_class=AssetClass.JPY_CASH.value,
                    currency=currency, market_value_native=value)
    if not name or not (us if kind == "us" else jp):
        raise _Invalid("銘柄コードまたは銘柄名が不正")
    qty = _amount(data.get("qty", ""), "保有数量")
    cost = _amount(data.get("cost", ""), "取得単価")
    price = _amount(data.get("price", ""), "現在値")
    if not qty or not price:
        raise _Invalid("保有数量・現在値は正数が必要")
    if abs(qty*price-value) > max(Decimal(".05"), qty*price*Decimal(".0001")):
        raise _Invalid("数量×現在値と評価額が不一致")
    return dict(symbol=code if us else code.removesuffix(".T")+".T", name=name,
                asset_class=(AssetClass.US_EQUITY if us else AssetClass.JP_EQUITY).value,
                quantity=qty, acquisition_price_native=cost, currency=currency,
                unit_price_native=price, market_value_native=value)


def read_broker_csv(path, broker="sbi"):
    """Read SBI section or flat CSV; Rakuten flat CSV uses the same field aliases."""
    if broker not in ("sbi", "rakuten"):
        raise ValueError("未対応の証券会社")
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp932"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("UTF-8 / Shift_JIS として読み込めません")
    result = ImportResult(encoding)
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    columns = section = None
    seen = set()
    while True:
        line = reader.line_num + 1
        try:
            row = [unicodedata.normalize("NFKC", s).strip() for s in next(reader)]
        except StopIteration:
            break
        except csv.Error:
            result.warnings.append(WarningRow(line, "CSV構文エラー。このレコードは取込不可"))
            continue
        nonempty = [s for s in row if s]
        if not nonempty:
            continue
        try:
            if row[0] == "合計" and len(row) == 3:
                cur = CURRENCIES.get(row[1])
                if not cur or cur in result.declared:
                    raise _Invalid("合計の通貨が不明または重複")
                result.declared[cur] = _amount(row[2], "合計")
                continue
            if broker == "sbi" and len(nonempty) == 1 and row[0] and (
                    len(row) == 1 or row[0].split("(")[0].strip() in KINDS):
                heading = row[0].split("(")[0].strip()
                if heading not in KINDS and "(" not in row[0] and "信用" not in row[0]:
                    raise _Invalid("未対応の単独行または付記")
                section = KINDS.get(heading)
                columns = None
                if not section or "信用" in row[0]:
                    section = "unsupported"
                    raise _Invalid("未対応のセクションまたは付記")
                continue
            fields = _header(row)
            keys = {k for k, _ in fields if k}
            if "value" in keys and keys.intersection({"name", "code", "combined"}):
                columns = fields
                continue
            if not columns:
                raise _Invalid("対応するヘッダーなし")
            item = _convert(row, columns, section, line)
            if item["asset_class"] == AssetClass.JPY_CASH.value:
                result.cash_equivalents.append(item)
                result.warnings.append(WarningRow(line, "投資信託は分離。指数近似を指定しない場合は価格取得対象外"))
            elif item["symbol"] in seen:
                raise _Invalid("同一銘柄の重複。口座別明細の合算を確認してください")
            else:
                seen.add(item["symbol"])
                result.holdings.append(item)
        except _Invalid as exc:
            result.warnings.append(WarningRow(line, str(exc)))
    for cur, amount in result.declared.items():
        if result.totals().get(cur) != amount:
            result.warnings.append(WarningRow(0, cur + "の評価額合計が不一致"))
    if not result.holdings and not result.cash_equivalents:
        result.warnings.append(WarningRow(0, "取り込める明細なし"))
    return result


def save_local_json(result, path):
    """Write once outside Git worktrees. Decimal strings preserve the original scale."""
    target = Path(path).expanduser()
    if not target.name.endswith(".local.json") or target.is_symlink():
        raise ValueError("通常ファイルの *.local.json を指定してください")
    if any((parent / ".git").is_file() or (parent / ".git" / "HEAD").is_file()
           for path in (target.absolute(), target.resolve())
           for parent in path.parents):
        raise ValueError("リポジトリ内への保存は禁止です")
    target = target.resolve()
    items = result.holdings + result.cash_equivalents
    if not items:
        raise ValueError("保存可能な明細なし")
    payload = json.dumps({"holdings": items}, default=str, ensure_ascii=False, indent=2)
    fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(payload)
    return target
