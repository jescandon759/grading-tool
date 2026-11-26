"""
Datos de investigacion (lo corre GitHub Actions; tambien a mano: python scripts/research_job.py [--forzar])

1. data/ff_daily.csv      Fama-French 5 factores + momentum diarios (biblioteca de Kenneth French).
2. data/calibracion.json  Score -> probabilidad historica de ganarle al SPY (10 anios, universo point-in-time).
                          Se recalcula si tiene mas de 28 dias.
Si algo falla, no toca los archivos anteriores.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data  # noqa: E402
import econ  # noqa: E402
import research as rs  # noqa: E402

CALIB_PATH = ROOT / "data" / "calibracion.json"


def update_ff():
    ff = econ.download_ff()
    if len(ff) < 1000 or "Mkt-RF" not in ff:
        raise ValueError("Archivo de Fama-French incompleto")
    ff = ff[ff.index >= "2000-01-01"]
    ff.round(6).to_csv(econ.FF_PATH)
    print(f"Fama-French: {len(ff)} dias, ultimo {ff.index[-1]:%Y-%m-%d}")


def update_calib(forzar: bool = False, years: int = 10):
    if CALIB_PATH.exists() and not forzar:
        gen = pd.Timestamp(json.loads(CALIB_PATH.read_text()).get("generado", "2000-01-01"))
        if (pd.Timestamp.today() - gen).days < 28:
            print("Calibracion reciente; no se recalcula")
            return
    inicio = pd.Timestamp.today() - pd.DateOffset(years=years)
    tick = data.members_between(inicio)
    print(f"Descargando {len(tick)} tickers ({years + 1} anios)...")
    close, _, rep = data.download_prices(tick + ["SPY"], period=f"{years + 1}y")
    if "SPY" not in close or close.shape[1] < 0.6 * len(tick):
        raise SystemExit("Datos insuficientes para calibrar")
    bench, px_ = close["SPY"], close.drop(columns="SPY")
    sectors = data.sp500_universe().set_index("Ticker")["Sector"]
    c = rs.calibrate(px_, bench, lambda d: data.membership_mask(d, px_.columns), sectors)
    c["tickers"] = int(px_.shape[1])
    CALIB_PATH.write_text(json.dumps(c, ensure_ascii=False, indent=1))
    print("Calibracion lista:", {k: list(v) for k, v in c["scores"].items()})


if __name__ == "__main__":
    ok = True
    for paso in (update_ff, lambda: update_calib("--forzar" in sys.argv)):
        try:
            paso()
        except Exception as ex:          # un paso que falla no tumba al otro
            ok = False
            print("ERROR:", ex)
    sys.exit(0 if ok else 1)
