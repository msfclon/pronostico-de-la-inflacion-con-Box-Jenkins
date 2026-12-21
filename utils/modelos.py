"""Datos, estimación SARIMA, pesos psi, pronósticos a pasos, intervenciones y bootstrap.

Notación (Guerrero): phi(B) Phi(B^s) ∇^d ∇_s^D [T(Z_t) - eps_t] = c + theta(B) Theta(B^s) a_t,
con theta(B) = 1 - theta_1 B - ... (signo de Guerrero). statsmodels usa 1 + theta_1 B, así que
los parámetros MA se reportan con el signo cambiado."""

#=== Librerías ===============================================
import json
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config as cfg
from utils import pruebas


#=== Datos y decisiones ======================================
def cargar_datos():
    """Serie procesada del Paso 1 (índice mensual, columnas inpc, inflacion, muestra)."""
    if not cfg.ARCHIVO_PROCESADO.exists():
        raise SystemExit('Falta datos/inpc_procesado.csv: corre primero 01_datos.py')
    df = pd.read_csv(cfg.ARCHIVO_PROCESADO, index_col='fecha', parse_dates=True)
    df.index.freq = 'MS'
    return df


def muestras():
    """Regresa (serie completa desde INICIO_MODELO, entrenamiento, validación, datos con 2014)."""
    df = cargar_datos()
    z = df.loc[cfg.INICIO_MODELO:, 'inpc']
    return z, z.iloc[:-cfg.N_VALIDACION], z.iloc[-cfg.N_VALIDACION:], df


def leer_decisiones():
    return json.loads(cfg.DECISIONES.read_text(encoding='utf-8')) if cfg.DECISIONES.exists() else {}


def guardar_decisiones(**nuevas):
    dec = leer_decisiones()
    dec.update(nuevas)
    cfg.DECISIONES.write_text(json.dumps(dec, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def requiere(*claves):
    """Lee decisiones previas y avisa qué script correr si faltan."""
    dec = leer_decisiones()
    faltan = [c for c in claves if c not in dec]
    if faltan:
        raise SystemExit(f'Faltan decisiones {faltan}: corre los pasos anteriores (main.py).')
    return dec


def guardar_tabla(df, nombre, index=True, formato='%.6g'):
    """Guarda una tabla en CSV; formato = cifras significativas (más para niveles como ℓ_t ≈ 500)."""
    cfg.DIR_TABLAS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.DIR_TABLAS / f'{nombre}.csv', index=index, float_format=formato, encoding='utf-8-sig')


#=== Transformación ==========================================
def transformar(z, lam):
    """Box-Cox; con lambda = 1 se deja la serie en su escala (la traslación Z - 1 no cambia nada) y
    con lambda = 0 se usa ESCALA_LOG * log Z (mismo modelo, unidades de 100 log)."""
    if lam == 1:
        return z.copy()
    return cfg.ESCALA_LOG * np.log(z) if lam == 0 else pruebas.boxcox(z, lam)


def simbolo(lam):
    """Nombre de la serie transformada para títulos y tablas (ℓₜ = ESCALA_LOG · log Zₜ)."""
    return 'Zₜ' if lam == 1 else ('ℓₜ' if lam == 0 else 'T(Zₜ)')


def inversa(y, lam):
    if lam == 1:
        return y
    return np.exp(y / cfg.ESCALA_LOG) if lam == 0 else (lam * y + 1) ** (1 / lam)


def derivada_inversa(y, lam):
    if lam == 1:
        return np.ones_like(y)
    return np.exp(y / cfg.ESCALA_LOG) / cfg.ESCALA_LOG if lam == 0 else (lam * y + 1) ** (1 / lam - 1)


#=== Especificación ==========================================
def especificacion(orden, estacional, constante, intervenciones=(), mensuales=False):
    """mensuales = True agrega indicadoras mensuales en ∇T(Z_t) (solo la referencia determinista)."""
    return {'orden': tuple(orden), 'estacional': tuple(estacional), 'constante': bool(constante),
            'intervenciones': [dict(i) for i in intervenciones], 'mensuales': bool(mensuales)}


def especificacion_candidato(v, constante, intervenciones=()):
    """Especificación de un candidato de config.py; 'constante' del candidato manda sobre la del Paso 3."""
    return especificacion(v['orden'], v['estacional'], v.get('constante', constante), intervenciones,
                          v.get('mensuales', False))


def candidatos_config(incluir_referencia=True):
    """Candidatos de config.py más la referencia determinista si está activada."""
    cand = dict(cfg.CANDIDATOS)
    if incluir_referencia and cfg.INCLUIR_REFERENCIA_DUMMIES:
        cand[cfg.CLAVE_REFERENCIA] = cfg.REFERENCIA_DETERMINISTA
    return cand


def etiqueta(clave):
    """Nombre para tablas y gráficas; la referencia determinista se marca como tal."""
    return 'Referencia determinista' if clave == cfg.CLAVE_REFERENCIA else f'Modelo {clave}'


FORMAS_ES = {'pulso': 'pulso', 'escalon': 'escalón', 'decaimiento': 'decaimiento', 'gradual': 'gradual',
             'deriva': 'cambio temporal de deriva'}


def nombre_modelo(spec, corto=False):
    p, d, q = spec['orden']
    P, D, Q = spec['estacional']
    txt = f'SARIMA({p},{d},{q})({P},{D},{Q}){cfg.S}'
    if spec.get('mensuales'):
        txt = f'ARIMA({p},{d},{q}) + indicadoras mensuales'
    if spec['intervenciones'] and not corto:
        txt += ' + ' + ', '.join(f"{FORMAS_ES[i['forma']]} {i['fecha'][:7]}" for i in spec['intervenciones'])
    return txt


def k_arma(spec):
    return spec['orden'][0] + spec['orden'][2] + spec['estacional'][0] + spec['estacional'][2]


#=== Intervenciones ==========================================
def variable_intervencion(indice, fecha, forma, delta=None, fin=None):
    """Respuesta de la intervención a un impulso unitario (Guerrero, cuadro 7.1):
    pulso P_t, escalón S_t, decaimiento delta^(t-I) y gradual (1 - delta^(t-I+1))/(1 - delta).
    'deriva' = ω (S_t^(I) - S_t^(fin+1)) / ∇: rampa de I a fin y nivel fijo después, es decir, un
    cambio temporal de la deriva de ∇T(Z_t) entre I y fin."""
    t = (indice.year - pd.Timestamp(fecha).year) * 12 + (indice.month - pd.Timestamp(fecha).month)
    despues = t >= 0
    if forma == 'pulso':
        x = (t == 0).astype(float)
    elif forma == 'escalon':
        x = despues.astype(float)
    elif forma == 'decaimiento':
        x = np.where(despues, delta ** np.clip(t, 0, None), 0.0)
    elif forma == 'gradual':
        x = np.where(despues, (1 - delta ** (np.clip(t, 0, None) + 1)) / (1 - delta), 0.0)
    elif forma == 'deriva':
        largo = (pd.Timestamp(fin).year - pd.Timestamp(fecha).year) * 12 + pd.Timestamp(fin).month - pd.Timestamp(fecha).month + 1
        x = np.clip(t + 1, 0, largo).astype(float)
    else:
        raise ValueError(f'Forma de intervención desconocida: {forma}')
    return np.asarray(x, float)


def exog_intervenciones(indice, intervenciones):
    if not intervenciones:
        return None
    return pd.DataFrame({f"w_{i['fecha'][:7]}_{i['forma']}": variable_intervencion(indice, i['fecha'], i['forma'], i.get('delta'),
                                                                                  i.get('fin'))
                         for i in intervenciones}, index=indice)


def exog_mensual(indice):
    """Indicadoras mensuales acumuladas C_jt = #{s en [INICIO_MODELO, t]: mes(s) = j}, de modo que
    ∇C_jt = D_jt: en el nivel entran acumuladas y en ∇T(Z_t) son las indicadoras de cada mes.
    Dependen solo de la fecha, así que sirven igual para estimar y para pronosticar."""
    t0 = pd.Timestamp(cfg.INICIO_MODELO)
    m = (indice.year - t0.year) * 12 + (indice.month - t0.month)
    return pd.DataFrame({f'm_{j:02d}': np.where(m >= (j - t0.month) % 12, (m - (j - t0.month) % 12) // 12 + 1, 0)
                         .astype(float) for j in range(1, 13)}, index=indice)


def exog_spec(indice, spec):
    """Todas las variables exógenas del modelo: intervenciones e indicadoras mensuales."""
    partes = [x for x in (exog_intervenciones(indice, spec['intervenciones']),
                          exog_mensual(indice) if spec.get('mensuales') else None) if x is not None]
    return pd.concat(partes, axis=1) if partes else None


#=== Estimación ==============================================
def _modelo(y, spec):
    return SARIMAX(y, exog=exog_spec(y.index, spec),
                   order=spec['orden'], seasonal_order=(*spec['estacional'], cfg.S),
                   trend='c' if spec['constante'] else 'n', simple_differencing=True)


def _ajustar_fijo(y, spec, cov_type='approx', inicio=None):
    """Máxima verosimilitud con los delta fijos; errores estándar con el hessiano numérico.
    En las reestimaciones del bootstrap se omiten (cov_type='none') y se arranca de los
    parámetros estimados (inicio), que solo acelera la búsqueda del mismo máximo."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = _modelo(y, spec).fit(start_params=inicio, disp=False, maxiter=cfg.MAX_ITER, cov_type=cov_type)
    res.spec = spec
    return res


def ajustar(y, spec):
    """Estima el modelo. Los delta de intervenciones dinámicas sin valor se estiman por
    verosimilitud perfil (búsqueda acotada, una coordenada a la vez)."""
    spec = especificacion(**spec)
    dinamicas = [i for i in spec['intervenciones'] if i['forma'] in ('decaimiento', 'gradual') and i.get('delta') is None]
    lo, hi, _ = cfg.DELTA_REJILLA
    for i in dinamicas:
        i['delta'] = 0.5
    # En el perfil cada ajuste arranca del anterior y omite el hessiano: solo acelera la búsqueda
    inicio = {'params': None}
    for _ in range(2 if len(dinamicas) > 1 else 1):
        for i in dinamicas:
            def menos_ll(dlt):
                i['delta'] = dlt
                r = _ajustar_fijo(y, spec, cov_type='none', inicio=inicio['params'])
                inicio['params'] = r.params
                return -r.llf
            i['delta'] = optimize.minimize_scalar(menos_ll, bounds=(lo, hi), method='bounded',
                                                  options={'xatol': 1e-3}).x
    for i in dinamicas:
        i['delta_estimada'] = True
    return _ajustar_fijo(y, spec, inicio=inicio['params'])


def evaluar_formas(y, spec_base, fechas, formas):
    """Estima el modelo con una combinación de formas de intervención (una por fecha) y resume
    lo que se usa para comparar formas: ω y su significancia, δ, atípicos y criterios. Está en el
    módulo (no en el script) para poder repartirla entre procesos."""
    interv = [{'fecha': f, 'forma': fm} for f, fm in zip(fechas, formas)]
    res = ajustar(y, especificacion(spec_base['orden'], spec_base['estacional'], spec_base['constante'], interv,
                                    spec_base.get('mensuales', False)))
    par = tabla_parametros(res)
    omegas = par[par['parametro'].str.startswith('ω')]
    atip = pruebas.atipicos(residuos(res), cfg.UMBRAL_ATIPICO)
    return {'formas': ' + '.join(formas),
            'omegas': '; '.join(f"{v:.3f} (ee {s:.3f})" for v, s in zip(omegas['estimacion'], omegas['ee'])),
            'deltas': '; '.join(f"{i['delta']:.3f}" for i in res.spec['intervenciones'] if 'delta' in i),
            'omegas_significativos': bool(omegas['significativo'].astype(bool).all()),
            'sigma_a': np.sqrt(res.params['sigma2']), 'max_abs_e': atip['estandarizado'].abs().max(),
            'n_atipicos': int(atip['atipico'].sum()), **criterios(res), 'spec': res.spec,
            'omegas_lista': [float(v) for v in omegas['estimacion']]}


def parametros_hasta(z_hasta, spec, lam):
    """Reestima el modelo con datos hasta el último mes de z_hasta (mismos órdenes e intervenciones;
    los δ se reestiman) y regresa la tabla de parámetros. Sirve para revisar la estabilidad de los
    parámetros al agregar datos; está en el módulo para repartirla entre procesos."""
    spec = dict(spec, intervenciones=[{k: v for k, v in i.items() if k not in ('delta', 'delta_estimada')}
                                      for i in spec['intervenciones']])
    tabla = tabla_parametros(ajustar(transformar(z_hasta, lam), spec))
    return tabla.assign(fin_muestra=z_hasta.index[-1], n=len(z_hasta))


def filtrar(y, spec, params):
    """Aplica el filtro de Kalman con parámetros dados (sin reestimar)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = _modelo(y, spec).filter(params)
    res.spec = spec
    return res


def criterios(res):
    """AIC y BIC contando también los delta estimados de las intervenciones."""
    k = len(res.params) + sum(bool(i.get('delta_estimada')) for i in res.spec['intervenciones'])
    n = res.nobs
    return {'loglik': res.llf, 'k': k, 'n': n, 'AIC': -2 * res.llf + 2 * k, 'BIC': -2 * res.llf + k * np.log(n)}


def residuos(res):
    """Residuos a_t: innovaciones del filtro estandarizadas por su varianza exacta y
    reescaladas por s_a, de modo que todas tienen varianza s2_a bajo el modelo."""
    v = res.filter_results.standardized_forecasts_error[0]
    return pd.Series(v * np.sqrt(res.params['sigma2']), index=res.resid.index)


#=== Parámetros en notación de Guerrero ======================
def _nombre_guerrero(nombre):
    if nombre == 'intercept':
        return 'c', 1
    if nombre == 'sigma2':
        return 'σ²_a', 1
    if nombre.startswith('ar.S.L'):
        return f'Φ{int(nombre[6:]) // cfg.S}', 1
    if nombre.startswith('ma.S.L'):
        return f'Θ{int(nombre[6:]) // cfg.S}', -1
    if nombre.startswith('ar.L'):
        return f'φ{nombre[4:]}', 1
    if nombre.startswith('ma.L'):
        return f'θ{nombre[4:]}', -1
    if nombre.startswith('m_'):
        return f'δ mes {int(nombre[2:])}', 1
    fecha, forma = nombre[2:].split('_', 1)
    return f'ω {fecha} {FORMAS_ES.get(forma, forma)}', 1


def tabla_parametros(res, alpha=cfg.ALPHA):
    """Estimación, error estándar, prueba t, valor p e intervalo al (1-alpha)."""
    z = stats.norm.ppf(1 - alpha / 2)
    filas = []
    for nombre, b, ee in zip(res.params.index, res.params.values, res.bse.values):
        etiqueta, signo = _nombre_guerrero(nombre)
        b = signo * b
        t = b / ee if ee > 0 else np.nan
        filas.append({'parametro': etiqueta, 'estimacion': b, 'ee': ee, 't': t,
                      'valor_p': 2 * stats.norm.sf(abs(t)), 'li': b - z * ee, 'ls': b + z * ee})
    tabla = pd.DataFrame(filas)
    tabla['significativo'] = ((tabla['li'] > 0) | (tabla['ls'] < 0)).astype(object)
    tabla.loc[tabla['parametro'] == 'σ²_a', ['t', 'valor_p', 'significativo']] = np.nan
    for i in res.spec['intervenciones']:
        if i.get('delta_estimada'):
            tabla.loc[len(tabla)] = {'parametro': f"δ {i['fecha'][:7]} {i['forma']}", 'estimacion': i['delta']}
    return tabla


def correlaciones(res):
    """Correlaciones entre estimadores (sin sigma2)."""
    cov = res.cov_params().drop(index='sigma2', columns='sigma2')
    with np.errstate(invalid='ignore'):
        de = np.sqrt(np.diag(cov))
    corr = cov / np.outer(de, de)
    nombres = [_nombre_guerrero(n)[0] for n in cov.index]
    signos = np.array([_nombre_guerrero(n)[1] for n in cov.index])
    return pd.DataFrame(corr.values * np.outer(signos, signos), index=nombres, columns=nombres)


#=== Polinomios, raíces y pesos psi ==========================
def polinomios(res):
    """Coeficientes en potencias ascendentes. Regulares en B; estacionales en x = B^s."""
    return {'φ(B)': np.r_[1, -res.arparams] if res.spec['orden'][0] else np.r_[1.0],
            'θ(B)': np.r_[1, res.maparams] if res.spec['orden'][2] else np.r_[1.0],
            'Φ(B^s)': np.r_[1, -res.seasonalarparams] if res.spec['estacional'][0] else np.r_[1.0],
            'Θ(B^s)': np.r_[1, res.seasonalmaparams] if res.spec['estacional'][2] else np.r_[1.0]}


def _expandir(coef_x, s):
    out = np.zeros((len(coef_x) - 1) * s + 1)
    out[::s] = coef_x
    return out


def polinomios_totales(res):
    """AR total phi(B) Phi(B^s) (1-B)^d (1-B^s)^D y MA total theta(B) Theta(B^s)."""
    pol = polinomios(res)
    d, D = res.spec['orden'][1], res.spec['estacional'][1]
    ar = np.convolve(pol['φ(B)'], _expandir(pol['Φ(B^s)'], cfg.S))
    for _ in range(d):
        ar = np.convolve(ar, [1, -1])
    for _ in range(D):
        ar = np.convolve(ar, _expandir(np.r_[1, -1], cfg.S))
    ma = np.convolve(pol['θ(B)'], _expandir(pol['Θ(B^s)'], cfg.S))
    return ar, ma


def raices(res):
    """Raíces de cada polinomio y su módulo mínimo (en B para los regulares y en B^s
    para los estacionales). Admisible si todos los módulos superan UMBRAL_RAIZ."""
    filas = []
    for nombre, coef in polinomios(res).items():
        if len(coef) > 1:
            r = np.roots(coef[::-1])
            filas.append({'polinomio': nombre, 'raices': '; '.join(f'{x:.4f}' for x in r),
                          'modulo_min': np.abs(r).min()})
    tabla = pd.DataFrame(filas, columns=['polinomio', 'raices', 'modulo_min'])
    tabla['fuera_circulo'] = tabla['modulo_min'] > cfg.UMBRAL_RAIZ
    return tabla


def pesos_psi(ar, ma, H):
    """psi(B) = theta*(B) / Phi*(B), con psi_0 = 1 (Guerrero usa psi_0 = -1; solo cambia el
    signo, las varianzas son iguales): psi_j = theta*_j - Σ_{i=1}^{j} Phi*_i psi_{j-i}."""
    psi = np.zeros(H)
    for j in range(H):
        psi[j] = (ma[j] if j < len(ma) else 0.0) - sum(ar[i] * psi[j - i] for i in range(1, min(j, len(ar) - 1) + 1))
    psi[0] = 1.0
    return psi


#=== Pronóstico a pasos ======================================
def _componentes(res, y):
    """Parte estocástica N_t = T(Z_t) - eps_t, constante e innovaciones alineadas con y."""
    spec = res.spec
    x = exog_spec(y.index, spec)
    beta = res.params[x.columns].values if x is not None else np.zeros(0)
    efecto = x.values @ beta if x is not None else np.zeros(len(y))
    N = y.values - efecto
    a = pd.Series(0.0, index=y.index)
    a.loc[res.resid.index] = res.resid.values
    c = res.params.get('intercept', 0.0)
    return N, a.values, c, beta


def efecto_futuro(res, indice):
    x = exog_spec(indice, res.spec)
    if x is None:
        return np.zeros(len(indice))
    return x.values @ res.params[x.columns].values


def pronostico(res, y, H):
    """Pronóstico a h = 1..H con la ecuación en diferencias del modelo (choques futuros = 0)
    y error estándar s_a (Σ_{j<h} psi_j^2)^(1/2). Todo en la escala transformada."""
    ar, ma = polinomios_totales(res)
    N, a, c, _ = _componentes(res, y)
    n = len(N)
    N = np.r_[N, np.zeros(H)]
    a = np.r_[a, np.zeros(H)]
    for t in range(n, n + H):
        N[t] = c - sum(ar[i] * N[t - i] for i in range(1, len(ar))) \
                 + sum(ma[j] * a[t - j] for j in range(1, len(ma)))
    fechas = pd.date_range(y.index[-1] + pd.DateOffset(months=1), periods=H, freq='MS')
    psi = pesos_psi(ar, ma, H)
    ee = np.sqrt(res.params['sigma2'] * np.cumsum(psi ** 2))
    return pd.DataFrame({'h': np.arange(1, H + 1), 'pronostico_t': N[n:] + efecto_futuro(res, fechas),
                         'ee_t': ee, 'psi': psi}, index=pd.Index(fechas, name='fecha'))


def intervalos(fc, lam, niveles=cfg.NIVELES):
    """Intervalos normales en la escala transformada y regreso a la escala original
    (con lambda != 1 el pronóstico regresado es la mediana)."""
    out = pd.DataFrame({'h': fc['h'], 'pronostico': inversa(fc['pronostico_t'].values, lam),
                        'ee_t': fc['ee_t']}, index=fc.index)
    for nivel in niveles:
        z = stats.norm.ppf(0.5 + nivel / 2)
        out[f'li_{int(nivel*100)}'] = inversa(fc['pronostico_t'].values - z * fc['ee_t'].values, lam)
        out[f'ls_{int(nivel*100)}'] = inversa(fc['pronostico_t'].values + z * fc['ee_t'].values, lam)
    return out


def inflacion_pronostico(fc, tabla, z_obs, lam, sigma2, niveles=cfg.NIVELES):
    """Inflación interanual pi = 100 (Z_t / Z_{t-12} - 1) a partir del pronóstico del INPC.
    Si Z_{t-12} es observado, los límites del INPC se trasladan directo. Si también es
    pronóstico (h > 12), se usa la covarianza de los errores e(h) y e(h-12):
        Cov = s2_a Σ_{j=0}^{h-13} psi_j psi_{j+12};
    con logaritmo es exacta (log del cociente = diferencia de errores) y con otro lambda se
    aplica el método delta."""
    out = pd.DataFrame(index=fc.index)
    psi, pt, ee = fc['psi'].values, fc['pronostico_t'].values, fc['ee_t'].values
    for k, fecha in enumerate(fc.index):
        base = fecha - pd.DateOffset(months=cfg.S)
        if base in z_obs.index:
            out.loc[fecha, 'pronostico'] = 100 * (tabla['pronostico'].iloc[k] / z_obs[base] - 1)
            for nivel in niveles:
                for lado in ('li', 'ls'):
                    col = f'{lado}_{int(nivel*100)}'
                    out.loc[fecha, col] = 100 * (tabla[col].iloc[k] / z_obs[base] - 1)
            out.loc[fecha, 'denominador'] = 'observado'
            continue
        j = k - cfg.S                                  # posición del denominador pronosticado
        h = k + 1
        cov = sigma2 * np.sum(psi[:h - cfg.S] * psi[cfg.S:h])
        V = np.array([[ee[k] ** 2, cov], [cov, ee[j] ** 2]])
        g1, g2 = inversa(pt[k], lam), inversa(pt[j], lam)
        cociente = g1 / g2
        out.loc[fecha, 'pronostico'] = 100 * (cociente - 1)
        if lam == 0:
            centro, de, f = np.log(cociente), np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1]) / cfg.ESCALA_LOG, np.exp
        else:
            grad = np.array([derivada_inversa(pt[k], lam) / g2, -g1 * derivada_inversa(pt[j], lam) / g2 ** 2])
            centro, de, f = cociente, np.sqrt(grad @ V @ grad), (lambda u: u)
        for nivel in niveles:
            z = stats.norm.ppf(0.5 + nivel / 2)
            out.loc[fecha, f'li_{int(nivel*100)}'] = 100 * (f(centro - z * de) - 1)
            out.loc[fecha, f'ls_{int(nivel*100)}'] = 100 * (f(centro + z * de) - 1)
        out.loc[fecha, 'denominador'] = 'pronosticado'
    return out


def pronosticar_desde(z_hasta, spec, lam, H, z_hist):
    """Reestima con datos hasta el origen (mismos órdenes e intervenciones; los δ se reestiman) y
    pronostica INPC e inflación interanual a h = 1..H. En el módulo para repartirla entre procesos."""
    y = transformar(z_hasta, lam)
    spec = dict(spec, intervenciones=[{k: v for k, v in i.items() if k not in ('delta', 'delta_estimada')}
                                      for i in spec['intervenciones']])
    res = ajustar(y, spec)
    fc = pronostico(res, y, H)
    inpc = intervalos(fc, lam)
    return inpc, inflacion_pronostico(fc, inpc, z_hist, lam, res.params['sigma2'])


#=== Bootstrap ===============================================
def trayectorias(res, y, choques):
    """Simula trayectorias futuras con la ecuación del modelo. choques: arreglo R x H.
    Regresa R x H en la escala transformada (incluye el efecto de las intervenciones)."""
    ar, ma = polinomios_totales(res)
    N, a, c, _ = _componentes(res, y)
    R, H = choques.shape
    L = max(len(ar), len(ma))
    Nh = np.tile(N[-L:], (R, 1))
    ah = np.tile(a[-L:], (R, 1))
    Nh = np.c_[Nh, np.zeros((R, H))]
    ah = np.c_[ah, choques]
    for t in range(L, L + H):
        Nh[:, t] = c - sum(ar[i] * Nh[:, t - i] for i in range(1, len(ar))) \
                     + ah[:, t] + sum(ma[j] * ah[:, t - j] for j in range(1, len(ma)))
    fechas = pd.date_range(y.index[-1] + pd.DateOffset(months=1), periods=H, freq='MS')
    return Nh[:, L:] + efecto_futuro(res, fechas)


def bootstrap(res, y, H, R, semilla):
    """Bootstrap de residuos centrados: choques futuros sorteados con reemplazo."""
    e = residuos(res).values
    e = e - e.mean()
    rng = np.random.default_rng(semilla)
    return trayectorias(res, y, rng.choice(e, size=(R, H), replace=True))


def bootstrap_reestimacion(res, y, H, B, R_por, semilla):
    """Bootstrap con incertidumbre de parámetros: cada réplica genera una serie artificial con
    el modelo estimado y residuos remuestreados, reestima los parámetros (mismos órdenes e
    intervenciones) y pronostica desde los datos reales con los nuevos parámetros."""
    rng = np.random.default_rng(semilla)
    e = residuos(res).values
    e = e - e.mean()
    ar, ma = polinomios_totales(res)
    N, _, c, _ = _componentes(res, y)
    L = max(len(ar), len(ma))
    efecto = y.values - N
    spec_fijo = especificacion(**res.spec)       # los delta quedan fijos en su estimación
    for i in spec_fijo['intervenciones']:
        i.pop('delta_estimada', None)
    salida = []
    for _ in range(B):
        a_sim = np.r_[np.zeros(L), rng.choice(e, size=len(N) - L, replace=True)]
        N_sim = N.copy()
        for t in range(L, len(N)):
            N_sim[t] = c - sum(ar[i] * N_sim[t - i] for i in range(1, len(ar))) \
                         + a_sim[t] + sum(ma[j] * a_sim[t - j] for j in range(1, len(ma)))
        y_sim = pd.Series(N_sim + efecto, index=y.index)
        res_b = _ajustar_fijo(y_sim, spec_fijo, cov_type='none', inicio=res.params)
        res_real = filtrar(y, spec_fijo, res_b.params)
        salida.append(trayectorias(res_real, y, rng.choice(e, size=(R_por, H), replace=True)))
    return np.vstack(salida)


def intervalos_bootstrap(sim_t, lam, fechas, niveles=cfg.NIVELES):
    """Percentiles de las trayectorias simuladas, en la escala original."""
    sim = inversa(sim_t, lam)
    out = pd.DataFrame({'h': np.arange(1, sim.shape[1] + 1), 'mediana': np.median(sim, axis=0)},
                       index=pd.Index(fechas, name='fecha'))
    for nivel in niveles:
        out[f'li_{int(nivel*100)}'] = np.percentile(sim, 50 * (1 - nivel), axis=0)
        out[f'ls_{int(nivel*100)}'] = np.percentile(sim, 50 * (1 + nivel), axis=0)
    return out, sim


def inflacion_bootstrap(sim, z_obs, fechas, niveles=cfg.NIVELES):
    """Inflación interanual por trayectoria: el denominador es observado o simulado."""
    tray = pd.DataFrame(sim, columns=fechas)
    pis = {}
    for fecha in fechas:
        base = fecha - pd.DateOffset(months=cfg.S)
        den = z_obs[base] if base in z_obs.index else tray[base].values
        pis[fecha] = 100 * (tray[fecha].values / den - 1)
    out = pd.DataFrame(index=pd.Index(fechas, name='fecha'))
    out['mediana'] = [np.median(v) for v in pis.values()]
    for nivel in niveles:
        out[f'li_{int(nivel*100)}'] = [np.percentile(v, 50 * (1 - nivel)) for v in pis.values()]
        out[f'ls_{int(nivel*100)}'] = [np.percentile(v, 50 * (1 + nivel)) for v in pis.values()]
    return out


#=== Verificación de supuestos (Paso 6) ======================
def verificar(res, alpha=cfg.ALPHA):
    """Los ocho supuestos del reporte del FIX. Regresa (resumen Sí/No, detalle numérico,
    tabla de atípicos, tabla de Ljung-Box)."""
    spec = res.spec
    a = residuos(res)
    n = len(a)
    media = pruebas.prueba_t_media(a, alpha)
    bp = pruebas.breusch_pagan(a, alpha)
    norm = pruebas.normalidad(a, alpha)
    lb = pruebas.ljung_box(a, cfg.REZAGOS_LB, k_arma(spec), alpha)
    dw = pruebas.prueba_dw(a)
    par = tabla_parametros(res, alpha)
    # Las indicadoras mensuales de la referencia se juzgan en bloque (prueba F del Paso 3), no una a una
    par_prueba = par.dropna(subset=['significativo'])
    par_prueba = par_prueba[~par_prueba['parametro'].str.startswith('δ mes')]
    raiz = raices(res)
    corr = correlaciones(res)
    max_corr = np.abs(corr.values[np.triu_indices(len(corr), 1)]).max() if len(corr) > 1 else 0.0
    atip = pruebas.atipicos(a, cfg.UMBRAL_ATIPICO)
    lista_atip = atip[atip['atipico']]

    cumple = {
        '1. Media cero': not media['rechaza'],
        '2. Varianza constante': not bp['rechaza'],
        '3. Normalidad': not norm['rechaza'],
        '4. Independencia': not (lb['rechaza'].any() or dw['rechaza']),
        '5. Parsimonia': bool(par_prueba['significativo'].astype(bool).all()),
        '6. Admisibilidad': bool(raiz['fuera_circulo'].all()) if len(raiz) else True,
        '7. Estabilidad': max_corr < cfg.UMBRAL_CORR,
        '8. Sin atípicos': lista_atip.empty,
    }
    no_sig = ', '.join(par_prueba.loc[~par_prueba['significativo'].astype(bool), 'parametro'])
    detalle_txt = {
        '1. Media cero': f"p = {media['valor_p']:.3f}",
        '2. Varianza constante': f"BP p = {bp['valor_p']:.3f}",
        '3. Normalidad': f"SW p = {norm['SW_p']:.3f}; AD p = {norm['AD_p']:.3f}; JB p = {norm['JB_p']:.3f}",
        '4. Independencia': 'LB p = ' + '/'.join(f'{p:.2f}' for p in lb['valor_p']) + f"; DW = {dw['DW']:.2f}",
        '5. Parsimonia': 'todos significativos' if not no_sig else f'no signif.: {no_sig}',
        '6. Admisibilidad': f"módulo mín. = {raiz['modulo_min'].min():.3f}" if len(raiz) else 'sin raíces',
        '7. Estabilidad': f'máx. |r| = {max_corr:.2f}' if np.isfinite(max_corr) else 'hessiano no invertible',
        '8. Sin atípicos': (f"máx. |e*| = {atip['estandarizado'].abs().max():.2f}" if lista_atip.empty else
                            'atípicos: ' + ', '.join(f"{f:%Y-%m} ({v:+.2f})" for f, v in lista_atip['estandarizado'].items())),
    }
    resumen = {k: ('Sí' if v else 'No') + f' ({detalle_txt[k]})' for k, v in cumple.items()}
    crit = criterios(res)
    resumen['Supuestos que fallan'] = str(sum(not v for v in cumple.values()))
    resumen['Parámetros ARMA'] = str(k_arma(spec))
    resumen['AIC'] = f"{crit['AIC']:.3f}"
    resumen['BIC'] = f"{crit['BIC']:.3f}"

    detalle = {'n_residuos': n, 'media': media['media'], 'media_p': media['valor_p'],
               'BP_LM': bp['LM'], 'BP_p': bp['valor_p'], **{k: v for k, v in norm.items() if k != 'rechaza'},
               **{f'LB{k}_Q': q for k, q in zip(cfg.REZAGOS_LB, lb['Q'])},
               **{f'LB{k}_p': p for k, p in zip(cfg.REZAGOS_LB, lb['valor_p'])},
               'DW': dw['DW'], 'DW_li': dw['li'], 'DW_ls': dw['ls'],
               'modulo_min_raiz': raiz['modulo_min'].min() if len(raiz) else np.nan,
               'max_corr': max_corr, 'max_abs_e_std': atip['estandarizado'].abs().max(),
               'max_abs_e_stud': atip['estudentizado'].abs().max(), 'n_atipicos': len(lista_atip),
               'fallas': sum(not v for v in cumple.values()), 'k_arma': k_arma(spec), **crit,
               'convergio': bool(res.mle_retvals.get('converged', True)) if res.mle_retvals else True}
    return resumen, detalle, atip, lb


def seleccionar(detalles):
    """Criterio del FIX: menos supuestos fallidos, luego menos parámetros ARMA, luego menor BIC."""
    orden = pd.DataFrame(detalles).T.sort_values(['fallas', 'k_arma', 'BIC'])
    return orden.index[0], orden
