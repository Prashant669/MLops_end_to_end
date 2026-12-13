import subprocess
import sys
import time

import pytest

from trading import store


def test_busy_database_gives_clear_message(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_DATA_DIR", str(tmp_path))
    db = tmp_path / "trading.duckdb"
    holder = subprocess.Popen([sys.executable, "-c",
                               f"import duckdb,time; c=duckdb.connect(r'{db}'); print('ok', flush=True); time.sleep(30)"],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "ok"
        with pytest.raises(store.DatabaseBusy, match=f"process {holder.pid}"):
            store.connect(wait_s=1)
    finally:
        holder.kill()
