import json
from decimal import Decimal
from pathlib import Path

import pytest

from risklens.broker_csv import read_broker_csv, save_local_json
from risklens.local_loader import load_local_holdings
from risklens.shock import AssetClass

FIX = Path(__file__).parent / "fixtures" / "brokers"
HEADER = "商品区分,銘柄コード,銘柄名,保有数量,取得単価,現在値,評価額,通貨,備考\n"
ROW = "国内株式,5803,合成甲,2,100,120,240,JPY,PRIVATE_FIELD"


def parse(tmp_path, text):
    p = tmp_path / "example.csv"
    p.write_text(text, encoding="utf-8-sig")
    return read_broker_csv(p)


@pytest.mark.parametrize("broker", ["sbi", "rakuten"])
@pytest.mark.parametrize("encoding", ["utf-8", "shift_jis"])
def test_totals_and_roundtrip(tmp_path, broker, encoding):
    result = read_broker_csv(FIX / f"{broker}-{encoding}.csv", broker)
    assert result.encoding == ("cp932" if encoding == "shift_jis" else "utf-8-sig")
    assert result.totals() == result.declared == {"JPY": 35000, "USD": Decimal("350.75")}
    assert len(result.holdings) == 6 - len(result.warnings) == 4
    assert len(result.cash_equivalents) == 2
    assert all("価格取得対象外" in w.reason for w in result.warnings)
    assert [x["symbol"] for x in result.holdings] == ["5803.T", "123A.T", "ZZQA", "ZZQB"]
    assert result.holdings[-1]["quantity"] == 3
    assert result.holdings[-1]["acquisition_price_native"] == 45
    assert result.holdings[-1]["unit_price_native"] == Decimal("50.25")
    out = save_local_json(result, tmp_path / "portfolio.local.json")
    assert out.stat().st_mode & 0o077 == 0
    snapshot = load_local_holdings(out)
    assert len(snapshot.holdings) == 6
    assert [h.native_currency for h in snapshot.holdings[:4]] == ["JPY", "JPY", "USD", "USD"]
    assert sum(h.market_value_native for h in snapshot.holdings
               if h.asset_class == AssetClass.JPY_CASH) == 15000
    with pytest.raises(FileExistsError):
        save_local_json(result, out)


@pytest.mark.parametrize("field,bad", [(0, "債券"), (1, ""), (2, ""), (3, "0"), (4, ""),
                                       (5, "NaN"), (6, "999"), (7, "USD"), (6, "2,40")])
def test_warning_without_contents(tmp_path, field, bad):
    values = ROW.split(",")
    values[field] = bad
    result = parse(tmp_path, HEADER + ",".join(values) + "\n" + ROW)
    assert len(result.holdings) == len(result.warnings) == 1
    assert result.warnings[0].line == 2 and result.warnings[0].reason
    out = save_local_json(result, tmp_path / "example.local.json")
    assert "PRIVATE_FIELD" not in repr(result.warnings) + out.read_text()
    assert json.loads(out.read_text())["holdings"][0]["market_value_native"] == "240"


def test_duplicate_and_total(tmp_path):
    r = parse(tmp_path, HEADER + ROW + "\n" + ROW + "\n合計,JPY,480")
    assert len(r.holdings) == 1
    assert [w.line for w in r.warnings] == [3, 0]


def test_sbi_repeated_headers(tmp_path):
    r = parse(tmp_path, """株式（現物/特定預り）
銘柄（コード）,数量,取得単価,現在値,評価額
合成甲（5803）,1,12,13,13
米国株式（現物/一般預り）
銘柄（ティッカー）,数量,取得単価,現在値,評価額
ZZQA 合成乙,2,12,14,28
""")
    assert r.totals() == {"JPY": 13, "USD": 28}
    assert not r.warnings


def test_mixed_units(tmp_path):
    r = parse(tmp_path, HEADER.replace("評価額", "評価額(米ドル)") + ROW)
    assert not r.holdings and "通貨" in r.warnings[0].reason


def test_repo_and_symlink_refused(tmp_path):
    result = parse(tmp_path, HEADER + ROW)
    repo = tmp_path / "worktree"
    repo.mkdir()
    (repo / ".git").touch()
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    for base in (repo, alias, FIX):
        with pytest.raises(ValueError, match="リポジトリ"):
            save_local_json(result, base / "example.local.json")


def test_extension(tmp_path):
    with pytest.raises(ValueError, match="local.json"):
        save_local_json(parse(tmp_path, HEADER + ROW), tmp_path / "unsafe.json")


def test_unreadable(tmp_path):
    p = tmp_path / "broken.csv"
    p.write_bytes(b"\x81")
    with pytest.raises(ValueError, match="Shift_JIS"):
        read_broker_csv(p)


def test_bad_row_does_not_discard_next(tmp_path):
    result = parse(tmp_path, HEADER + "bad\n" + ROW)
    assert len(result.warnings) == 1
    assert len(result.holdings) == 1


def test_unsupported_credit(tmp_path):
    result = parse(tmp_path, "株式（信用/特定預り）\n" + HEADER + ROW)
    assert not result.holdings
    assert any(w.line == 3 for w in result.warnings)
