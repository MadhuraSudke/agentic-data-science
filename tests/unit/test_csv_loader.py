import pytest

from agentic_ds.config import Settings
from agentic_ds.domain.exceptions import DatasetValidationError
from agentic_ds.ingestion.csv_loader import load_csv, sanitise_filename

S = Settings()


def test_valid_csv_and_semicolon_delimiter():
    df, meta = load_csv(b"a;b\n1;2\n3;4\n", "x.csv", S)
    assert list(df.columns) == ["a", "b"] and len(df) == 2
    assert len(meta.content_sha256) == 64


@pytest.mark.parametrize("data,name", [
    (b"", "x.csv"),
    (b"a,b\n", "x.csv"),
    (b"a,a\n1,2\n", "x.csv"),
    (b"a,b\n\xff,1\n", "x.csv"),
    (b"a,b,c\n1,2,3\n4,5,6,7\n", "x.csv"),
    (b"a,b\n1,2\n", "x.exe"),
])
def test_invalid_files_raise_actionable_errors(data, name):
    with pytest.raises(DatasetValidationError):
        load_csv(data, name, S)


def test_row_limit_enforced():
    small = Settings(max_rows=2)
    with pytest.raises(DatasetValidationError):
        load_csv(b"a\n1\n2\n3\n", "x.csv", small)


def test_filename_sanitised():
    assert "/" not in sanitise_filename("../../etc/passwd.csv")