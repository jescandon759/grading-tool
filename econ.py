"""
Econometria aplicada a una accion:
  - GJR-GARCH(1,1): volatilidad que viene en rachas y sube mas con las caidas que con las subidas.
  - Escenarios por simulacion historica filtrada (FHS): rangos de rendimiento a 1, 3 y 12 meses.
  - Fama-French 5 factores + momentum: a que factores conocidos se parece una serie de rendimientos
    y si queda alpha propio (errores Newey-West).
No predice la direccion del precio: el rango dice que tan ancho puede ser el movimiento.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

ROOT = Path(__file__).parent
FF_PATH = ROOT / "data" / "ff_daily.csv"
FF_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FF_FILES = {"ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "mom": "F-F_Momentum_Factor_daily_CSV.zip"}
DRIFT_ANUAL = 0.07      # supuesto neutral: rendimiento promedio historico de la bolsa (no es pronostico)

FF_NOMBRES = {
    "Mkt-RF": ("Mercado", "se mueve con la bolsa", "se mueve menos que la bolsa"),
    "SMB": ("Tamaño", "se comporta como empresa pequeña", "se comporta como empresa grande"),
    "HML": ("Valor", "se comporta como acción 'barata' (value)", "se comporta como acción de crecimiento (growth)"),
    "RMW": ("Rentabilidad", "se parece a empresas muy rentables", "se parece a empresas poco rentables"),
    "CMA": ("Inversión", "se parece a empresas conservadoras al invertir", "se parece a empresas que invierten agresivamente"),
    "Mom": ("Momentum", "se parece a las acciones que vienen subiendo", "se parece a las acciones que vienen cayendo"),
}


# ---------------------------------------------------------------- GJR-GARCH
def _gjr_var(params, r):
    mu, om, a, g, b = params
    e = r - mu
    # s2_t = om + (a + g*1[e_{t-1}<0]) e_{t-1}^2 + b s2_{t-1}  -> filtro lineal (rapido)
    x = np.empty(len(e))
    x[0] = e.var() * (1 - b)
    x[1:] = om + (a + g * (e[:-1] < 0)) * e[:-1] ** 2
    return e, lfilter([1.0], [1.0, -b], x)


def _nll(params, r):
    mu, om, a, g, b = params
    if om <= 0 or a < 0 or g < 0 or b < 0 or a + g / 2 + b >= 0.999:
        return 1e10
    e, s2 = _gjr_var(params, r)
    if np.any(s2 <= 0):
        return 1e10
    return 0.5 * np.sum(np.log(s2) + e ** 2 / s2)


def fit_gjr(returns: pd.Series) -> dict:
    """Ajusta GJR-GARCH(1,1) por cuasi-maxima verosimilitud. returns = rendimientos diarios simples.
    Trabaja en % (escala estable). Devuelve parametros, volatilidad actual y de largo plazo (anualizadas)."""
    r = returns.dropna().astype(float).values * 100
    if len(r) < 250:
        raise ValueError("Se necesitan al menos ~250 días de precios")
    v = r.var()
    x0 = [r.mean(), v * 0.05, 0.05, 0.08, 0.85]
    best = None
    for start in (x0, [r.mean(), v * 0.02, 0.03, 0.05, 0.90]):
        res = minimize(_nll, start, args=(r,), method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
        if best is None or res.fun < best.fun:
            best = res
    mu, om, a, g, b = best.x
    e, s2 = _gjr_var(best.x, r)
    pers = a + g / 2 + b
    s2_next = om + (a + g * (e[-1] < 0)) * e[-1] ** 2 + b * s2[-1]
    lr = om / (1 - pers)
    return {"mu": mu, "omega": om, "alpha": a, "gamma": g, "beta": b, "persistencia": pers,
            "z": e / np.sqrt(s2), "s2_next": s2_next, "e_last": e[-1],
            "vol_actual": float(np.sqrt(s2_next * 252) / 100), "vol_largo": float(np.sqrt(lr * 252) / 100),
            "vida_media": float(np.log(0.5) / np.log(pers)) if 0 < pers < 1 else np.nan, "n": len(r)}


def simulate(fit: dict, horizons=(21, 63, 252), n_paths: int = 4000, seed: int = 7,
             drift_anual: float = DRIFT_ANUAL) -> pd.DataFrame:
    """Simulacion historica filtrada: se remuestrean los shocks estandarizados reales (colas gordas
    incluidas) y la volatilidad evoluciona con el GJR-GARCH. Deriva neutral = promedio de mercado."""
    rng = np.random.default_rng(seed)
    z = fit["z"][np.isfinite(fit["z"])]
    z = (z - z.mean()) / z.std()
    om, a, g, b = fit["omega"], fit["alpha"], fit["gamma"], fit["beta"]
    H = max(horizons)
    s2 = np.full(n_paths, fit["s2_next"])
    mu_d = np.log1p(drift_anual) / 252             # log diario (fraccion)
    logret = np.zeros(n_paths)
    out = {}
    for t in range(1, H + 1):
        sh = z[rng.integers(0, len(z), n_paths)]
        e = np.sqrt(s2) * sh
        logret += mu_d - 0.5 * s2 / 1e4 + e / 100      # e y s2 en %; -s2/2 = ajuste de convexidad
        s2 = om + (a + g * (e < 0)) * e ** 2 + b * s2
        if t in horizons:
            out[t] = np.expm1(logret)
    filas = {}
    for h, r in out.items():
        filas[h] = {"P5": np.percentile(r, 5), "P25": np.percentile(r, 25), "Mediana": np.median(r),
                    "P75": np.percentile(r, 75), "P95": np.percentile(r, 95),
                    "Prob. caída >10%": float((r < -0.10).mean()), "Prob. subida >10%": float((r > 0.10).mean())}
    return pd.DataFrame(filas).T


def scenarios(close: pd.Series, years: int = 5, **kw) -> tuple[dict, pd.DataFrame]:
    px = close.dropna()
    px = px[px.index >= px.index[-1] - pd.DateOffset(years=years)]
    fit = fit_gjr(px.pct_change().dropna())
    return fit, simulate(fit, **kw)


# ---------------------------------------------------------------- FAMA-FRENCH
def _parse_ff_csv(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    head = None
    rows = []
    for ln in lines:
        s = ln.strip()
        if head is None and "," in s and re.search(r"Mkt-RF|Mom", s):
            head = [c.strip() for c in s.split(",")][1:]
            continue
        if head is not None and re.match(r"^\d{8}\s*,", s):
            parts = [p.strip() for p in s.split(",")]
            rows.append([parts[0]] + parts[1:1 + len(head)])
        elif head is not None and rows and s and not re.match(r"^\d", s):
            break                                        # fin de la seccion diaria
    df = pd.DataFrame(rows, columns=["fecha"] + head)
    df["fecha"] = pd.to_datetime(df["fecha"], format="%Y%m%d")
    df = df.set_index("fecha").apply(pd.to_numeric, errors="coerce") / 100
    df.columns = [c.strip() for c in df.columns]
    return df.replace([-99.99, -999], np.nan)


def download_ff(timeout: int = 30) -> pd.DataFrame:
    import requests
    partes = []
    for key, fn in FF_FILES.items():
        r = requests.get(FF_BASE + fn, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
        partes.append(_parse_ff_csv(text))
    ff = partes[0].join(partes[1], how="left")
    ff = ff.rename(columns={c: "Mom" for c in ff.columns if c.lower().startswith("mom")})
    return ff


def load_ff(path: Path = FF_PATH, download_if_missing: bool = True) -> pd.DataFrame:
    """Factores diarios (fraccion). Primero el archivo del repo (lo actualiza el job semanal);
    si no existe, se descarga de la biblioteca de Kenneth French."""
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    if download_if_missing:
        return download_ff()
    raise FileNotFoundError(path)


def _newey_west(X, resid, lags):
    n = len(resid)
    XtX_inv = np.linalg.pinv(X.T @ X)
    u = X * resid[:, None]
    S = u.T @ u
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = u[l:].T @ u[:-l]
        S += w * (G + G.T)
    return np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))


def ff_regression(ret: pd.Series, ff: pd.DataFrame, ppy: float = 252, factores=None) -> dict:
    """(ret - RF) = a + sum(b_k * factor_k) + e. ret y ff con el MISMO periodo (diario o agregado).
    Devuelve alpha anual, t (Newey-West), cargas, sus t y R2."""
    factores = factores or [c for c in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom") if c in ff]
    d = pd.concat([ret.rename("r"), ff[factores + ["RF"]]], axis=1, sort=True).dropna()
    if len(d) < 24:
        return {}
    y = (d["r"] - d["RF"]).values
    X = np.column_stack([np.ones(len(d)), d[factores].values])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    lags = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    se = _newey_west(X, resid, max(lags, 1))
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else np.nan
    return {"Alpha anual": float(b[0] * ppy), "Alpha t-stat": float(b[0] / se[0]) if se[0] > 0 else np.nan,
            "R2": float(r2), "n": len(d), "desde": d.index[0], "hasta": d.index[-1],
            "cargas": pd.DataFrame({"Carga": b[1:], "t-stat": b[1:] / se[1:]}, index=factores)}


def ff_por_periodo(ff: pd.DataFrame, entradas, salidas) -> pd.DataFrame:
    """Compone los factores diarios en los mismos periodos del backtest (entrada -> salida)."""
    lg = np.log1p(ff).cumsum()
    filas = []
    for e0, e1 in zip(entradas, salidas):
        a = lg[lg.index <= e0]
        bq = lg[lg.index <= e1]
        if a.empty or bq.empty or bq.index[-1] <= a.index[-1]:
            filas.append(pd.Series(np.nan, index=ff.columns))
            continue
        filas.append(np.expm1(bq.iloc[-1] - a.iloc[-1]))
    return pd.DataFrame(filas, index=pd.Index(entradas)).astype(float)


def ff_backtest(res: pd.DataFrame, ff: pd.DataFrame, ppy: float) -> dict:
    """Alpha Fama-French 5 + momentum del Top N neto de un backtest (filas con 'entrada'/'salida')."""
    if res is None or res.empty or ff is None or ff.empty:
        return {}
    f = ff_por_periodo(ff, res["entrada"], res["salida"])
    f.index = res.index
    return ff_regression(res["Top N neto"], f, ppy)


def ff_lectura(cargas: pd.DataFrame) -> list[str]:
    """Traduce las cargas a frases. Solo menciona las significativas (|t| >= 2)."""
    out = []
    for k, row in cargas.iterrows():
        nom, pos, neg = FF_NOMBRES.get(k, (k, "carga positiva", "carga negativa"))
        if k == "Mkt-RF":
            b = row["Carga"]
            out.append(f"**{nom}:** beta {b:.2f} → " + ("más volátil que la bolsa" if b > 1.15 else
                       "menos volátil que la bolsa" if b < 0.85 else "se mueve parecido a la bolsa"))
        elif abs(row["t-stat"]) >= 2:
            out.append(f"**{nom}:** {pos if row['Carga'] > 0 else neg} (carga {row['Carga']:+.2f})")
    return out
