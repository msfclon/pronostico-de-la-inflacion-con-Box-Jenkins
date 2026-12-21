"""Pruebas estadísticas del proyecto. Cada función regresa un diccionario legible
con el estadístico, el valor p o el valor crítico y la decisión."""

#=== Librerías ===============================================
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan, normal_ad
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller, kpss

from config import ALPHA, ALPHA_ESTACIONARIEDAD, ADF_CRITERIO, ADF_MAX_REZAGOS, KPSS_REZAGOS


def decision(rechaza, alpha):
    return f'Se rechaza H0 al {alpha:.0%}' if rechaza else f'No se rechaza H0 al {alpha:.0%}'


#=== Box-Cox =================================================
def boxcox(z, lam):
    """T(Z) = (Z^lam - 1)/lam si lam != 0; log Z si lam = 0."""
    return np.log(z) if abs(lam) < 1e-10 else (z ** lam - 1) / lam


def boxcox_perfil(z, rejilla, dif=1, alpha=ALPHA):
    """Log-verosimilitud perfil de lambda en el modelo de trabajo ∇^dif T(Z_t) = mu + a_t,
    a_t ~ N(0, s2). Incluye el jacobiano (lam - 1) Σ log Z_t para que las escalas sean comparables:
        l(lam) = -(m/2) log s2(lam) + (lam - 1) Σ log Z_t.
    Intervalo al (1-alpha): {lam : l(lam) >= l(lam_hat) - chi2_1(1-alpha)/2}."""
    z = np.asarray(z, float)
    log_z = np.log(z[dif:]).sum()

    def ll(lam):
        w = np.diff(boxcox(z, lam), n=dif)
        return -len(w) / 2 * np.log(w.var()) + (lam - 1) * log_z

    perfil = pd.DataFrame({'lambda': rejilla, 'loglik': [ll(l) for l in rejilla]})
    i = perfil['loglik'].idxmax()
    corte = perfil.loc[i, 'loglik'] - stats.chi2.ppf(1 - alpha, 1) / 2
    dentro = perfil.loc[perfil['loglik'] >= corte, 'lambda']
    return perfil, perfil.loc[i, 'lambda'], (dentro.min(), dentro.max()), corte, ll


#=== Estacionariedad =========================================
def rezagos_max(n):
    """Regla de Schwert (1989) para el máximo de rezagos del ADF."""
    return ADF_MAX_REZAGOS or int(np.floor(12 * (n / 100) ** 0.25))


def adf(x, regresion, alpha=ALPHA_ESTACIONARIEDAD):
    """Dickey-Fuller aumentada. H0: raíz unitaria. regresion: 'n', 'c' o 'ct'."""
    x = pd.Series(x).dropna()
    tau, p, k, n, crit, _ = adfuller(x, regression=regresion, autolag=ADF_CRITERIO,
                                     maxlag=rezagos_max(len(x)))
    critico = crit[f'{alpha:.0%}']
    return {'tau': tau, 'valor_p': p, 'rezagos': k, 'critico': critico, 'rechaza': tau < critico}


def prueba_kpss(x, regresion, alpha=ALPHA_ESTACIONARIEDAD):
    """KPSS. H0: estacionariedad (en nivel 'c' o alrededor de tendencia 'ct')."""
    x = pd.Series(x).dropna()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # aviso de valor p fuera de tabla; se decide con el crítico
        eta, p, k, crit = kpss(x, regression=regresion, nlags=KPSS_REZAGOS)
    critico = crit[f'{alpha:.0%}']
    return {'eta': eta, 'valor_p': p, 'rezagos': k, 'critico': critico, 'rechaza': eta > critico}


def prueba_t_media(x, alpha=ALPHA):
    """Prueba t de media cero. H0: mu = 0."""
    x = np.asarray(pd.Series(x).dropna(), float)
    t, p = stats.ttest_1samp(x, 0.0)
    return {'media': x.mean(), 'de': x.std(ddof=1), 'n': len(x), 't': t, 'valor_p': p, 'rechaza': p < alpha}


def anova_meses(x, alpha=ALPHA):
    """Prueba F de igualdad de medias por mes (ANOVA de un factor).
    H0: las 12 medias mensuales son iguales. Regresa la prueba y las medias con IC."""
    x = pd.Series(x).dropna()
    grupos = [g.values for _, g in x.groupby(x.index.month)]
    F, p = stats.f_oneway(*grupos)
    resumen = x.groupby(x.index.month).agg(['mean', 'std', 'count'])
    gl_error = len(x) - 12
    s_comb = np.sqrt(sum((len(g) - 1) * g.var(ddof=1) for g in grupos) / gl_error)
    margen = stats.t.ppf(1 - alpha / 2, gl_error) * s_comb / np.sqrt(resumen['count'])
    resumen['li'], resumen['ls'] = resumen['mean'] - margen, resumen['mean'] + margen
    prueba = {'F': F, 'gl1': 11, 'gl2': gl_error, 'valor_p': p, 'rechaza': p < alpha}
    return prueba, resumen


def prueba_t_media_corregida(x, rezagos_sig, alpha=ALPHA):
    """t de la media con la varianza de una serie autocorrelacionada (Guerrero, 4.1.5):
    Var(W̄) ≈ (s²/n)(1 + 2 Σ r_k), sumando solo los rezagos k significativos de la FAC.
    Regresa la t clásica y la corregida con sus valores p (normal)."""
    x = pd.Series(x).dropna()
    n, media, s = len(x), x.mean(), x.std(ddof=1)
    r = np.array([x.autocorr(k) for k in rezagos_sig]) if len(rezagos_sig) else np.zeros(0)
    factor = 1 + 2 * r.sum()
    t_clasica = media / (s / np.sqrt(n))
    t_corr = media / np.sqrt(s ** 2 / n * factor) if factor > 0 else np.nan
    p = 2 * stats.norm.sf(abs(t_corr))
    return {'media': media, 'n': n, 't_clasica': t_clasica, 'p_clasica': 2 * stats.t.sf(abs(t_clasica), n - 1),
            'suma_r': r.sum(), 'factor': factor, 't_corregida': t_corr, 'p_corregida': p,
            'rezagos_sumados': ' '.join(map(str, rezagos_sig)), 'rechaza': p < alpha}


def anova_interaccion(x, periodos, alpha=ALPHA):
    """Prueba F de interacción mes × periodo (ANOVA de dos factores, modelos anidados):
    compara medias mes + periodo (patrón común) contra medias por celda mes × periodo.
    H0: el patrón mensual es el mismo en todos los periodos. periodos: {nombre: (inicio, fin)}."""
    x = pd.Series(x).dropna()
    partes = []
    for nombre, (ini, fin) in periodos.items():
        t = x.loc[ini:fin].to_frame('w')
        t['periodo'], t['mes'] = nombre, t.index.month
        partes.append(t)
    d = pd.concat(partes)
    meses = pd.get_dummies(d['mes'], prefix='m', dtype=float)
    per = pd.get_dummies(d['periodo'], dtype=float).iloc[:, 1:]
    X0 = np.column_stack([meses, per])
    celdas = pd.get_dummies(d['mes'].astype(str) + '_' + d['periodo'], dtype=float)
    ssr = [np.sum((d['w'] - M @ np.linalg.lstsq(M, d['w'], rcond=None)[0]) ** 2) for M in (X0, celdas.values)]
    gl1, gl2 = celdas.shape[1] - X0.shape[1], len(d) - celdas.shape[1]
    F = (ssr[0] - ssr[1]) / gl1 / (ssr[1] / gl2)
    p = stats.f.sf(F, gl1, gl2)
    medias = d.groupby(['mes', 'periodo'])['w'].mean().unstack()
    return {'F': F, 'gl1': gl1, 'gl2': gl2, 'valor_p': p, 'rechaza': p < alpha, 'n': len(d)}, medias


#=== Raíces unitarias estacionales (Guerrero 5.4) ============
def _pol(*factores):
    """Producto de polinomios en B (coeficientes en potencias ascendentes)."""
    out = np.r_[1.0]
    for f in factores:
        out = np.convolve(out, f)
    return out


def filtros_franses():
    """Filtros de Franses (1991) para la prueba HEGY mensual (Guerrero, ec. 5.4.26-5.4.32).
    Cada Y_k elimina de 1 - B^12 el factor de su frecuencia, así que Y_k · factor = ±(1 - B^12).
    En Y4 y Y5 se usa (1 + B² + B⁴) como en Franses; el libro imprime (1 + B⁴ + B⁸), que no
    factoriza 1 - B^12 (el producto tendría grado 14)."""
    r3 = np.sqrt(3)
    B4, B4B8, B2B4 = [1, 0, 0, 0, -1], [1, 0, 0, 0, 1, 0, 0, 0, 1], [1, 0, 1, 0, 1]
    filtros = {'Y1': (_pol([1, 1], [1, 0, 1], B4B8), [1, -1]),
               'Y2': (-_pol([1, -1], [1, 0, 1], B4B8), [1, 1]),
               'Y3': (-_pol([1, 0, -1], B4B8), [1, 0, 1]),
               'Y4': (-_pol(B4, [1, -r3, 1], B2B4), [1, r3, 1]),
               'Y5': (-_pol(B4, [1, r3, 1], B2B4), [1, -r3, 1]),
               'Y6': (-_pol(B4, [1, 0, -1, 0, 1], [1, -1, 1]), [1, 1, 1]),
               'Y7': (-_pol(B4, [1, 0, -1, 0, 1], [1, 1, 1]), [1, -1, 1])}
    dif12 = np.r_[1, np.zeros(11), -1]
    for nombre, (coef, factor) in filtros.items():
        assert np.allclose(np.abs(np.convolve(coef, factor)), np.abs(dif12)), nombre
    return {k: v[0] for k, v in filtros.items()}


def _filtrar(y, coef):
    """Σ_j c_j y_{t-j}; los primeros len(coef) - 1 valores quedan como nan."""
    out = np.convolve(y, coef)[:len(y)]
    out[:len(coef) - 1] = np.nan
    return out


def _rezagar(x, k):
    return np.r_[np.full(k, np.nan), x[:len(x) - k]] if k else x


def _mco(yv, X):
    """MCO: coeficientes, matriz de covarianzas y residuos."""
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    e = yv - X @ beta
    s2 = e @ e / (len(yv) - X.shape[1])
    return beta, s2 * np.linalg.inv(X.T @ X), e


def _prueba_F(beta, cov, idx):
    b = beta[idx]
    return b @ np.linalg.solve(cov[np.ix_(idx, idx)], b) / len(idx)


def _deterministas(meses, n, tendencia):
    """Indicadoras de los 12 meses (equivalen a constante + 11 indicadoras) y, si se pide, tendencia."""
    D = (meses[:, None] == np.arange(1, 13)[None, :]).astype(float)
    return np.c_[D, np.arange(n, dtype=float)] if tendencia else D


PARES_HEGY = [('Π3', 'Π4'), ('Π5', 'Π6'), ('Π7', 'Π8'), ('Π9', 'Π10'), ('Π11', 'Π12')]


def hegy_estadisticos(y, meses, rezagos, tendencia=True, filtros=None):
    """Regresión de Franses (Guerrero, ec. 5.4.33) con indicadoras mensuales y tendencia:
    ∇12 y_t = Σ δ_j D_jt + β t + Π1 Y1,t-1 + Π2 Y2,t-1 + Π3 Y3,t-1 + Π4 Y3,t-2 + ... + Π12 Y7,t-2
              + Σ_{i=1}^{k} c_i ∇12 y_{t-i} + a_t.
    Regresa t(Π1), t(Π2), F por parejas, F(Π3..Π12), F(Π2..Π12) y los residuos."""
    y = np.asarray(y, float)
    n = len(y)
    filtros = filtros or filtros_franses()
    Y = {k: _filtrar(y, c) for k, c in filtros.items()}
    regs = [_rezagar(Y['Y1'], 1), _rezagar(Y['Y2'], 1)]
    for k in ('Y3', 'Y4', 'Y5', 'Y6', 'Y7'):
        regs += [_rezagar(Y[k], 1), _rezagar(Y[k], 2)]
    dep = np.r_[np.full(12, np.nan), y[12:] - y[:-12]]
    regs += [_rezagar(dep, i) for i in range(1, rezagos + 1)]
    X = np.column_stack(regs + [_deterministas(np.asarray(meses), n, tendencia)])
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(dep)
    beta, cov, e = _mco(dep[ok], X[ok])
    t = beta[:12] / np.sqrt(np.diag(cov)[:12])
    salida = {'t_Π1': t[0], 't_Π2': t[1]}
    for j, (a, b) in enumerate(PARES_HEGY):
        salida[f'F_{a}{b}'] = _prueba_F(beta, cov, [2 + 2 * j, 3 + 2 * j])
    salida['F_Π3..Π12'] = _prueba_F(beta, cov, list(range(2, 12)))
    salida['F_Π2..Π12'] = _prueba_F(beta, cov, list(range(1, 12)))
    return salida, e, int(ok.sum())


def ocsb_estadisticos(y, meses, rezagos):
    """Regresión OCSB (Guerrero, ec. 5.4.24):
    ∇∇12 y_t = Σ δ_j D_jt + β1 ∇12 y_{t-1} + β2 ∇ y_{t-12} + Σ_{i=1}^{k} c_i ∇∇12 y_{t-i} + a_t.
    Regresa t(β1), t(β2), F(β1, β2), los coeficientes y los residuos."""
    y = np.asarray(y, float)
    n = len(y)
    d12 = np.r_[np.full(12, np.nan), y[12:] - y[:-12]]
    d1 = np.r_[np.nan, np.diff(y)]
    dep = np.r_[np.nan, np.diff(d12)]
    regs = [_rezagar(d12, 1), _rezagar(d1, 12)] + [_rezagar(dep, i) for i in range(1, rezagos + 1)]
    X = np.column_stack(regs + [_deterministas(np.asarray(meses), n, False)])
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(dep)
    beta, cov, e = _mco(dep[ok], X[ok])
    se = np.sqrt(np.diag(cov)[:2])
    return {'β1': beta[0], 't_β1': beta[0] / se[0], 'β2': beta[1], 't_β2': beta[1] / se[1],
            'F_β1β2': _prueba_F(beta, cov, [0, 1])}, e, int(ok.sum())


def elegir_rezagos(funcion, y, meses, k_max, alpha=ALPHA, **kw):
    """Menor número de rezagos de la variable dependiente con el que los residuos de la
    regresión son ruido blanco (Ljung-Box en K = 12 y 24 no rechaza). Regresa (k, tabla)."""
    filas = []
    for k in range(k_max + 1):
        _, e, n = funcion(y, meses, k, **kw)
        lb = acorr_ljungbox(e, lags=[12, 24])['lb_pvalue'].values
        filas.append({'rezagos': k, 'n': n, 'LB12_p': lb[0], 'LB24_p': lb[1], 'ruido_blanco': bool((lb >= alpha).all())})
        if filas[-1]['ruido_blanco']:
            break
    tabla = pd.DataFrame(filas)
    return int(tabla['rezagos'].iloc[-1]), tabla


def montecarlo_estacional(funcion, generar, n, meses, R, semilla, **kw):
    """Distribución de los estadísticos bajo H0 con R series simuladas de tamaño n (mismos
    términos deterministas y rezagos). generar(a) construye la serie a partir de los choques."""
    rng = np.random.default_rng(semilla)
    sims = [funcion(generar(rng.standard_normal(n + 13)), meses, **kw)[0] for _ in range(R)]
    return pd.DataFrame(sims)


def h0_hegy(a):
    """y_t = y_{t-12} + a_t (raíces unitarias en todas las frecuencias)."""
    y = np.zeros(len(a))
    for t in range(12, len(a)):
        y[t] = y[t - 12] + a[t]
    return y[13:]


def h0_ocsb(a):
    """∇∇12 y_t = a_t."""
    y = np.zeros(len(a))
    for t in range(13, len(a)):
        y[t] = y[t - 1] + y[t - 12] - y[t - 13] + a[t]
    return y[13:]


#=== FAC y FACP ==============================================
def fac_facp(x, rezagos, alpha=ALPHA):
    """FAC y FACP muestrales (k = 1..rezagos) con sus bandas al (1-alpha):
    FAC con la fórmula de Bartlett, z (1 + 2 Σ_{j<k} r_j^2)^(1/2) / sqrt(n) (Guerrero, 4.1.7),
    y FACP con z / sqrt(n)."""
    from statsmodels.tsa.stattools import acf, pacf
    x = pd.Series(x).dropna()
    n = len(x)
    z = stats.norm.ppf(1 - alpha / 2)
    r = acf(x, nlags=rezagos, fft=False)[1:]
    phi = pacf(x, nlags=rezagos, method='ywm')[1:]
    banda_fac = z * np.sqrt((1 + 2 * np.r_[0, np.cumsum(r ** 2)[:-1]]) / n)
    return pd.DataFrame({'k': np.arange(1, rezagos + 1), 'fac': r, 'banda_fac': banda_fac,
                         'facp': phi, 'banda_facp': z / np.sqrt(n)})


#=== Supuestos de los residuos ===============================
def ljung_box(resid, rezagos, k_arma, alpha=ALPHA):
    """Ljung-Box con gl = K - (p + q + P + Q). H0: residuos no autocorrelacionados."""
    lb = acorr_ljungbox(resid, lags=rezagos, model_df=k_arma)
    lb['gl'] = [k - k_arma for k in rezagos]
    lb['rechaza'] = lb['lb_pvalue'] < alpha
    return lb.rename(columns={'lb_stat': 'Q', 'lb_pvalue': 'valor_p'})


def prueba_dw(resid):
    """Durbin-Watson, DW ≈ 2(1 - r1). Con n residuos se acepta independencia de primer orden
    si |r1| <= 2/sqrt(n), es decir, si DW está en [2 - 4/sqrt(n), 2 + 4/sqrt(n)]."""
    n = len(resid)
    dw = durbin_watson(resid)
    li, ls = 2 - 4 / np.sqrt(n), 2 + 4 / np.sqrt(n)
    return {'DW': dw, 'li': li, 'ls': ls, 'rechaza': not (li <= dw <= ls)}


def breusch_pagan(resid, alpha=ALPHA):
    """Breusch-Pagan original (1979), no la versión de Koenker: regresión de a_t^2 / s2 sobre
    una constante y el tiempo; LM = SCE/2 ~ chi2(1). H0: varianza constante."""
    t = np.arange(len(resid), dtype=float)
    X = np.column_stack([np.ones_like(t), t])
    lm, p, _, _ = het_breuschpagan(np.asarray(resid), X, robust=False)
    return {'LM': lm, 'valor_p': p, 'rechaza': p < alpha}


def normalidad(resid, alpha=ALPHA):
    """Shapiro-Wilk, Anderson-Darling y Jarque-Bera, más sesgo y curtosis en exceso con
    z_S = S / sqrt(6/n) y z_K = K / sqrt(24/n)."""
    a = np.asarray(resid, float)
    n = len(a)
    S, K = stats.skew(a), stats.kurtosis(a)
    zS, zK = S / np.sqrt(6 / n), K / np.sqrt(24 / n)
    sw = stats.shapiro(a)
    ad_stat, ad_p = normal_ad(a)
    jb = stats.jarque_bera(a)
    res = {
        'SW': sw.statistic, 'SW_p': sw.pvalue, 'AD': ad_stat, 'AD_p': ad_p,
        'JB': jb.statistic, 'JB_p': jb.pvalue,
        'S': S, 'z_S': zS, 'S_p': 2 * stats.norm.sf(abs(zS)),
        'K': K, 'z_K': zK, 'K_p': 2 * stats.norm.sf(abs(zK)),
    }
    res['rechaza'] = min(res['SW_p'], res['AD_p'], res['JB_p']) < alpha
    return res


def atipicos(resid, umbral):
    """Residuos estandarizados e*_t = a_t / s_a y estudentizados externos
    e**_t = a_t / s_(t), con s_(t) calculada sin la observación t."""
    a = pd.Series(resid)
    n = len(a)
    s = np.sqrt((a ** 2).mean())
    s_sin_t = np.sqrt(((a ** 2).sum() - a ** 2) / (n - 1))
    tabla = pd.DataFrame({'residuo': a, 'estandarizado': a / s, 'estudentizado': a / s_sin_t})
    tabla['atipico'] = (tabla['estandarizado'].abs() > umbral) | (tabla['estudentizado'].abs() > umbral)
    return tabla


#=== Regla empírica por Monte Carlo ==========================
def regla_empirica(resid, B, semilla, alpha=ALPHA):
    """Compara el % de residuos estandarizados dentro de ±1, ±2 y ±3 con el rango que se
    obtiene de B muestras N(0,1) del mismo tamaño, estandarizadas igual (percentiles
    alpha/2 y 1 - alpha/2)."""
    def pct_dentro(x):
        x = (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, ddof=1, keepdims=True)
        return np.stack([(np.abs(x) <= k).mean(axis=-1) * 100 for k in (1, 2, 3)], axis=-1)

    a = np.asarray(resid, float)
    sim = pct_dentro(np.random.default_rng(semilla).standard_normal((B, len(a))))
    obs = pct_dentro(a[None, :])[0]
    li, ls = np.percentile(sim, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    tabla = pd.DataFrame({
        'banda': ['±1', '±2', '±3'], 'pct_observado': obs,
        'pct_teorico': [100 * (2 * stats.norm.cdf(k) - 1) for k in (1, 2, 3)],
        'li_95': li, 'ls_95': ls,
    })
    tabla['compatible'] = (tabla['pct_observado'] >= li) & (tabla['pct_observado'] <= ls)
    return tabla, sim


#=== Análisis de intervención ================================
def estadistico_C(errores, s2, alpha=ALPHA):
    """C = Σ e_{I-2+h}(1)^2 / s2_a ~ chi2_H bajo H0: la intervención no tuvo efecto
    (Guerrero, sección 7.2)."""
    e = np.asarray(errores, float)
    C = (e ** 2).sum() / s2
    p = stats.chi2.sf(C, len(e))
    return {'C': C, 'H': len(e), 'critico': stats.chi2.ppf(1 - alpha, len(e)), 'valor_p': p,
            'rechaza': p < alpha}


#=== Estimaciones preliminares por momentos ==================
def estimaciones_momentos(r):
    """Estimaciones preliminares a partir de r1 y r2 (Guerrero, sección 4.1.6):
    AR(1) por Yule-Walker, phi1 = r1; AR(2) por Yule-Walker,
        phi1 = r1 (1 - r2) / (1 - r1^2),  phi2 = (r2 - r1^2) / (1 - r1^2);
    MA(1) con rho1 = -theta1 / (1 + theta1^2) (signo de Guerrero), raíz invertible."""
    r1, r2 = r[0], r[1]
    filas = [{'modelo': 'AR(1)', 'parametro': 'φ1', 'estimacion': r1, 'ecuacion': 'φ1 = r1'},
             {'modelo': 'AR(2)', 'parametro': 'φ1', 'estimacion': r1 * (1 - r2) / (1 - r1 ** 2),
              'ecuacion': 'φ1 = r1(1 − r2)/(1 − r1²)'},
             {'modelo': 'AR(2)', 'parametro': 'φ2', 'estimacion': (r2 - r1 ** 2) / (1 - r1 ** 2),
              'ecuacion': 'φ2 = (r2 − r1²)/(1 − r1²)'}]
    theta = (-1 + np.sqrt(1 - 4 * r1 ** 2)) / (2 * r1) if 0 < abs(r1) < 0.5 else np.nan
    filas.append({'modelo': 'MA(1)', 'parametro': 'θ1', 'estimacion': theta, 'ecuacion': 'r1 = −θ1/(1 + θ1²)'})
    return pd.DataFrame(filas)
