import pytest

from risklens.csv_prices import CsvSource
from risklens.prices import PriceError, load_prices


def test_local(tmp_path):
    path = tmp_path / "demo.csv"
    path.write_text("""日付,ティッカー,終値
2025-01-04,U,99
2025-01-03,U,12
2025-01-02,U,
2025-01-01,U,10
2025-01-01,USDJPY=X,101
2025-01-03,USDJPY=X,102
""", encoding="utf-8-sig")
    source = CsvSource(path)
    px, fx = load_prices(source, ["U"], "2025-01-01", "2025-01-04")
    assert px["U"].isna().tolist() == [False, True, False]
    assert px["U"].dropna().tolist() == [10, 12]
    assert fx.tolist() == [101, 102]
    with pytest.raises(PriceError, match="UNKNOWN"):
        load_prices(source, ["UNKNOWN"], "2025-01-01", "2025-01-04")


@pytest.mark.parametrize("row", ["2025-01-02,U,1,extra", "bad,U,1", "2025-01-01,,1", "2025-01-01,U,1",
                                 "2025-01-02,U,0", "2025-01-02,U,inf", "2025-01-02,U,bad"])
def test_invalid(tmp_path, row):
    path = tmp_path / "demo.csv"
    path.write_text(f"date,ticker,close\n2025-01-01,U,10\n{row}\n")
    with pytest.raises(PriceError):
        CsvSource(path)
