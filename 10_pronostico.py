"""Paso 10. Modelo final reestimado con la muestra completa (ene-15 a nov-26), verificación de los ocho
supuestos y pronóstico del INPC y de la inflación interanual hasta FIN_PRONOSTICO con la ecuación en
diferencias y los pesos ψ. Incluye el cálculo a mano de los tres primeros meses, la varianza exacta de
la inflación a h = 13, la comparación con las especificaciones alternativas y las gráficas de resumen."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib
import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.arima_process import arma2ma

import config as cfg
from utils import graficas as g
from utils.modelos import (ajustar, bootstrap, bootstrap_reestimacion, criterios, exog_spec, guardar_decisiones,
                           guardar_tabla, inflacion_bootstrap, inflacion_pronostico, intervalos, intervalos_bootstrap,
                           muestras, nombre_modelo, polinomios_totales, pronostico, requiere, tabla_parametros,
                           transformar)

verificacion = importlib.import_module('06_verificacion')


#=== Funciones ===============================================
def calculo_a_mano(res, y, z_obs, H=3):
    """Pronóstico de los primeros H meses del modelo Ref a mano. Con ε_t = efecto determinista
    (indicadoras mensuales acumuladas e intervenciones) y N_t = ℓ_t − ε_t:
        (1 − φB)∇N_t = a_t  ⇒  ∇N̂_T(h) = φ^h ∇N_T,   ℓ̂_T(h) = ℓ̂_T(h−1) + m_{T+h} + φ^h ∇N_T,
    con m_t = ∇ε_t (la δ del mes), ψ_j = 1 + φ + ... + φ^j y Var e(h) = σ² Σ_{j<h} ψ_j²."""
    phi, s2 = res.params['ar.L1'], res.params['sigma2']
    fechas = pd.date_range(y.index[-1] - pd.DateOffset(months=1), periods=H + 2, freq='MS')
    x = exog_spec(pd.date_range(y.index[0], fechas[-1], freq='MS'), res.spec)
    eps = pd.Series(x.values @ res.params[x.columns].values, index=x.index)
    m = eps.diff()
    T = y.index[-1]
    dN_T = (y[T] - y[T - pd.DateOffset(months=1)]) - m[T]
    z = stats.norm.ppf(0.975)
    filas = [('ℓ_T (nov-26)', y[T]), ('ℓ_{T−1} (oct-26)', y[T - pd.DateOffset(months=1)]),
             ('∇ℓ_T', y[T] - y[T - pd.DateOffset(months=1)]), ('m_T = δ_nov', m[T]),
             ('∇N_T = ∇ℓ_T − m_T', dN_T), ('φ̂1', phi), ('σ̂²_a', s2)]
    nivel, psi, var = y[T], [1.0], 0.0
    salida = []
    for h in range(1, H + 1):
        f = T + pd.DateOffset(months=h)
        u = phi ** h * dN_T
        nivel = nivel + m[f] + u
        var += s2 * psi[-1] ** 2
        ee = np.sqrt(var)
        Z = np.exp(nivel / cfg.ESCALA_LOG)
        base = z_obs[f - pd.DateOffset(months=cfg.S)]
        etq = g.fecha_es(f)
        filas += [(f'm_{{T+{h}}} = δ ({etq})', m[f]), (f'φ^{h} ∇N_T', u), (f'ℓ̂_T({h})', nivel),
                  (f'ψ_{h - 1}', psi[-1]), (f'Var e({h})', var), (f'ee({h})', ee),
                  (f'Ẑ_T({h}) = exp(ℓ̂/100)', Z),
                  (f'IC 95% INPC ({etq}) inferior', np.exp((nivel - z * ee) / cfg.ESCALA_LOG)),
                  (f'IC 95% INPC ({etq}) superior', np.exp((nivel + z * ee) / cfg.ESCALA_LOG)),
                  (f'INPC 12 meses antes ({g.fecha_es(f - pd.DateOffset(months=12))})', base),
                  (f'π̂ ({etq}) = 100(Ẑ/Z_{{t−12}} − 1)', 100 * (Z / base - 1))]
        salida.append(nivel)
        psi.append(psi[-1] + phi ** h)
    return pd.DataFrame(filas, columns=['concepto', 'valor']), np.array(salida)


def varianza_h13(fc, sigma2):
    """Varianza exacta del log de la inflación cuando el denominador también es pronóstico (h = 13):
    Var[e(13) − e(1)] = Var e(13) + Var e(1) − 2 Cov, con Cov = σ² ψ_0 ψ_12."""
    if len(fc) < 13:
        return None
    psi = fc['psi'].values
    v13, v1 = fc['ee_t'].iloc[12] ** 2, fc['ee_t'].iloc[0] ** 2
    cov = sigma2 * np.sum(psi[:1] * psi[cfg.S:13])
    v = v13 + v1 - 2 * cov
    centro = fc['pronostico_t'].iloc[12] - fc['pronostico_t'].iloc[0]
    z = stats.norm.ppf(0.975)
    return pd.Series({'Var e(13)': v13, 'Var e(1)': v1, 'Cov[e(13), e(1)] = σ² ψ0 ψ12': cov,
                      'Var[e(13) − e(1)]': v, 'ee': np.sqrt(v), '100 log(Ẑ(13)/Ẑ(1))': centro,
                      'π̂ dic-27 (%)': 100 * np.expm1(centro / cfg.ESCALA_LOG),
                      'IC 95% inferior (%)': 100 * np.expm1((centro - z * np.sqrt(v)) / cfg.ESCALA_LOG),
                      'IC 95% superior (%)': 100 * np.expm1((centro + z * np.sqrt(v)) / cfg.ESCALA_LOG)})


def resumen_alternativa(carpeta, clave, rw):
    """Supuestos que fallan (muestra completa), errores de validación y pronósticos de diciembre de una
    especificación guardada en otra carpeta de resultados."""
    base = cfg.RAIZ / carpeta
    sup = pd.read_csv(base / 'tablas' / '10_supuestos.csv', index_col=0, encoding='utf-8-sig').iloc[:, 0]
    fallan = [k.split('. ', 1)[1] for k, v in sup.items() if k[:1].isdigit() and str(v).startswith('No')]
    mov = pd.read_csv(base / 'tablas' / '09_origen_movil.csv', parse_dates=['origen', 'fecha'], encoding='utf-8-sig')
    if clave is not None and 'modelo' in mov:
        mov = mov[mov['modelo'] == clave]
    dec = json.loads((base / 'decisiones.json').read_text(encoding='utf-8'))
    return fila_comparacion(fallan, mov, dec['pronostico_final'], rw)


def fila_comparacion(fallan, mov, pron_final, rw):
    por_h = mov.groupby('h')['error_pi'].apply(lambda e: np.sqrt(np.mean(e ** 2)))
    fijo = mov[mov['origen'] == mov['origen'].min()]
    fila = {'supuestos_fallan': len(fallan), 'cuales': ', '.join(fallan) if fallan else 'ninguno'}
    for h in cfg.HORIZONTES_SELECCION:
        fila[f'RMSE_h{h}'] = por_h[h]
        fila[f'U_h{h}'] = por_h[h] / rw['por_h'][h]
    fila['RMSE_medio'] = np.mean([por_h[h] for h in cfg.HORIZONTES_SELECCION])
    fila['RMSE_fijo'] = np.sqrt(np.mean(fijo['error_pi'] ** 2))
    fila['U_fijo'] = fila['RMSE_fijo'] / rw['fijo']
    for f, v in pron_final.items():
        fila[f'pi_{f}'] = v['inflacion']
        fila[f'li_{f}'] = v.get('li_95_oficial', v['li_95'])
        fila[f'ls_{f}'] = v.get('ls_95_oficial', v['ls_95'])
    return fila


#=== Datos ===================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'spec_final', 'modelo_final', 'usar_bootstrap')
    lam = dec['lambda_']
    z, z_train, _, df = muestras()
    y = transformar(z, lam)
    fin = pd.Timestamp(cfg.FIN_PRONOSTICO)
    H = (fin.year - z.index[-1].year) * 12 + fin.month - z.index[-1].month

    #=== Estimación y verificación con la muestra completa ===
    res = ajustar(y, dec['spec_final'])
    resumen, detalle, atip = verificacion.guardar_verificacion(
        res, '10', 'Modelo final con la muestra completa: diagnóstico de residuos', ', ene-15 a nov-26')
    parametros = tabla_parametros(res)
    omega = parametros['parametro'].str.startswith('ω')
    for c_ in ('estimacion', 'li', 'ls'):
        parametros.loc[omega, f'efecto_pct_{c_}'] = 100 * np.expm1(parametros.loc[omega, c_] / cfg.ESCALA_LOG)
    mes = parametros['parametro'].str.startswith('δ mes')
    parametros.loc[mes, 'anual_pct'] = 100 * np.expm1(12 * parametros.loc[mes, 'estimacion'] / cfg.ESCALA_LOG)
    ancla = 100 * np.expm1(parametros.loc[mes, 'estimacion'].sum() / cfg.ESCALA_LOG)   # inflación anual de las δ

    #=== Pronóstico a pasos ==================================
    fc = pronostico(res, y, H)
    inpc = intervalos(fc, lam)
    pi = inflacion_pronostico(fc, inpc, df['inpc'], lam, res.params['sigma2'])
    a_mano, niveles_mano = calculo_a_mano(res, y, df['inpc'])
    assert np.allclose(niveles_mano, fc['pronostico_t'].values[:3]), 'El cálculo a mano no coincide con pronostico()'
    v13 = varianza_h13(fc, res.params['sigma2'])
    if v13 is not None:
        assert np.isclose(v13['IC 95% superior (%)'], pi['ls_95'].iloc[12]), 'Varianza a h = 13 no coincide'

    # Comprobación: pesos ψ contra statsmodels (arma2ma) y pronóstico de ∇ℓ_t contra el filtro de Kalman
    ar, ma = polinomios_totales(res)
    x_fut = exog_spec(pd.date_range(y.index[0], fc.index[-1], freq='MS'), res.spec).iloc[-H:]
    w_kalman = res.get_forecast(H, exog=x_fut).predicted_mean.values
    w_propio = pd.concat([y, fc['pronostico_t']]).diff().values[-H:]
    comprobacion = pd.DataFrame({'h': fc['h'].values, 'psi_propio': fc['psi'].values,
                                 'psi_statsmodels': arma2ma(ar, ma, lags=H), 'w_propio': w_propio,
                                 'w_kalman': w_kalman})
    comprobacion['dif_psi'] = comprobacion['psi_propio'] - comprobacion['psi_statsmodels']
    comprobacion['dif_w'] = comprobacion['w_propio'] - comprobacion['w_kalman']

    # Bootstrap: oficial solo si el Paso 8 lo pidió; con BOOTSTRAP_ROBUSTEZ se calcula para comparar
    boot = boot_pi = comparacion_boot = None
    if dec['usar_bootstrap'] or cfg.BOOTSTRAP_ROBUSTEZ:
        boot, sim = intervalos_bootstrap(bootstrap(res, y, H, cfg.R_BOOTSTRAP, cfg.SEMILLA), lam, fc.index)
        boot_pi = inflacion_bootstrap(sim, df['inpc'], fc.index)
        boot_r, sim_rn = intervalos_bootstrap(bootstrap_reestimacion(res, y, H, cfg.B_REESTIMACION,
                                                                     cfg.R_POR_REESTIMACION, cfg.SEMILLA), lam, fc.index)
        boot_r_pi = inflacion_bootstrap(sim_rn, df['inpc'], fc.index)
        comparacion_boot = pd.DataFrame({
            'h': fc['h'].values,
            'normal_pronostico': pi['pronostico'].values, 'normal_li_95': pi['li_95'].values,
            'normal_ls_95': pi['ls_95'].values, 'boot_mediana': boot_pi['mediana'].values,
            'boot_li_95': boot_pi['li_95'].values, 'boot_ls_95': boot_pi['ls_95'].values,
            'reest_mediana': boot_r_pi['mediana'].values, 'reest_li_95': boot_r_pi['li_95'].values,
            'reest_ls_95': boot_r_pi['ls_95'].values}, index=fc.index.strftime('%Y-%m'))
        for m_ in ('normal', 'boot', 'reest'):
            comparacion_boot[f'{m_}_ancho_95'] = comparacion_boot[f'{m_}_ls_95'] - comparacion_boot[f'{m_}_li_95']

    #=== Comparación con las especificaciones alternativas ===
    mov = pd.read_csv(cfg.DIR_TABLAS / '09_origen_movil.csv', parse_dates=['origen', 'fecha'], encoding='utf-8-sig')
    mov_ref = mov[mov['modelo'] == cfg.MODELO_FINAL]
    rw = {'por_h': mov_ref.groupby('h')['error_pa'].apply(lambda e: np.sqrt(np.mean(e ** 2))),
          'fijo': np.sqrt(np.mean(mov_ref.loc[mov_ref['origen'] == mov_ref['origen'].min(), 'error_pa'] ** 2))}
    dic = [f for f in pi.index if f.month == 12]
    usa_boot = bool(dec['usar_bootstrap'])
    banda_inpc, banda_pi = (boot, boot_pi) if usa_boot else (inpc, pi)
    pron_final = {f'{f:%Y-%m}': {'inflacion': pi.loc[f, 'pronostico'], 'li_95': banda_pi.loc[f, 'li_95'],
                                 'ls_95': banda_pi.loc[f, 'ls_95'], 'inpc': inpc.loc[f, 'pronostico']} for f in dic}
    fallan_ref = [k.split('. ', 1)[1] for k, v in resumen.items() if k[:1].isdigit() and v.startswith('No')]
    alternativas = {f'Ref: {nombre_modelo(res.spec, corto=True)}': fila_comparacion(fallan_ref, mov_ref, pron_final, rw)}
    for nombre_alt, (carpeta, clave) in cfg.ALTERNATIVAS.items():
        if (cfg.RAIZ / carpeta / 'decisiones.json').exists():
            alternativas[nombre_alt] = resumen_alternativa(carpeta, clave, rw)
    alternativas['Paseo aleatorio'] = {**{f'RMSE_h{h}': rw['por_h'][h] for h in cfg.HORIZONTES_SELECCION},
                                       'RMSE_medio': np.mean([rw['por_h'][h] for h in cfg.HORIZONTES_SELECCION]),
                                       'RMSE_fijo': rw['fijo']}
    alternativas = pd.DataFrame(alternativas).T

    #=== Resultados ==========================================
    cols = ['pronostico'] + [f'{l}_{int(n*100)}' for n in (0.80, 0.95) for l in ('li', 'ls')]
    final = pd.concat([inpc[['h', 'ee_t'] + cols].add_prefix('inpc_').rename(columns={'inpc_h': 'h', 'inpc_ee_t': 'ee'}),
                       fc[['pronostico_t', 'psi']], pi[cols + ['denominador']].add_prefix('inflacion_')], axis=1)
    if boot is not None:
        bandas = [f'{l}_{int(n*100)}' for n in (0.80, 0.95) for l in ('li', 'ls')]
        final = pd.concat([final, boot[bandas].add_prefix('inpc_boot_'), boot_pi[bandas].add_prefix('inflacion_boot_')],
                          axis=1)
    final.index = final.index.strftime('%Y-%m')
    guardar_tabla(final, '10_pronostico_final')
    guardar_tabla(parametros, '10_parametros', index=False)
    guardar_tabla(pd.DataFrame([{**criterios(res), 'ancla_anual_pct': ancla}]), '10_criterios', index=False)
    guardar_tabla(a_mano, '10_calculo_mano', index=False, formato='%.10g')
    if v13 is not None:
        guardar_tabla(v13.to_frame('valor'), '10_varianza_h13', formato='%.10g')
    guardar_tabla(comprobacion, '10_comprobacion_psi', index=False)
    guardar_tabla(alternativas, '10_alternativas')
    if comparacion_boot is not None:
        guardar_tabla(comparacion_boot, '10_bootstrap_comparacion')
    guardar_decisiones(pronostico_final=pron_final, fallas_muestra_completa=detalle['fallas'],
                       supuestos_fallan_completa=fallan_ref, criterios_completa=criterios(res))

    #=== Gráficas ============================================
    inicio = fc.index[0]
    hist = z.iloc[-cfg.MESES_HISTORIA:]
    pi_hist = df['inflacion'].reindex(hist.index)
    nombre = nombre_modelo(res.spec, corto=True)
    metodo = 'bootstrap de residuos' if usa_boot else 'normales (pesos ψ)'

    def abanico_final(ax, obs, bandas, punto, ylabel):
        g.abanico(ax, bandas.index, bandas, cfg.NIVELES)
        ax.plot(obs.index, obs, color=g.NAVY, lw=1.8, label='Observado')
        enlace = pd.concat([obs.iloc[-1:], punto])
        ax.plot(enlace.index, enlace, color=g.GOLD, lw=2.2, label='Pronóstico')
        g.linea_vertical(ax, inicio - pd.DateOffset(days=15), f'Inicio del pronóstico\n({g.fecha_es(inicio)})',
                         y=0.97, ha='right')
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Mes')
        g.eje_fechas(ax, 3)

    fig, ax = g.figura('Pronóstico del INPC: gráfica de abanico',
                       f'Índice base 2Q jul 2018 = 100; {nombre}, estimado de {g.fecha_es(z.index[0])} a '
                       f'{g.fecha_es(z.index[-1])}; intervalos {metodo} al 50, 80 y 95%', figsize=(11, 5.6))
    abanico_final(ax, hist, banda_inpc, inpc['pronostico'], 'Índice (2Q jul 2018 = 100)')
    ult = pd.concat([inpc['pronostico'], banda_inpc[['li_95', 'ls_95']]], axis=1).iloc[-1]
    ax.annotate(f"{g.fecha_es(inpc.index[-1])}: {ult['pronostico']:.2f}\n95%: [{ult['li_95']:.2f}, {ult['ls_95']:.2f}]",
                xy=(inpc.index[-1], ult['pronostico']), xytext=(-110, 45), textcoords='offset points', fontsize=8.5,
                arrowprops=dict(arrowstyle='-', color=g.CHARCOAL, lw=0.7))
    ax.legend(loc='upper left', ncol=2)
    g.guardar(fig, '10_abanico_inpc',
              nota=f'Nota: últimos {cfg.MESES_HISTORIA} meses observados; los intervalos se ensanchan con el horizonte '
                   'porque el INPC es un proceso integrado (d = 1).')

    def abanico_inflacion(ax, etiquetas_simples=False):
        ax.axhspan(*cfg.BANDA_META, color=g.GRID_GRIS, alpha=0.55, lw=0, zorder=0)
        ax.axhline(cfg.META, color=g.CHARCOAL, lw=1, ls=':', zorder=1)
        ax.annotate('Meta de Banxico: 3% ± 1 pp', xy=(hist.index[1], cfg.BANDA_META[0] + 0.08), fontsize=8.5,
                    color=g.CHARCOAL)
        abanico_final(ax, pi_hist, banda_pi, pi['pronostico'], 'Inflación anual (%)')
        for f in dic:
            ax.annotate(f"{g.fecha_es(f)}: {pi.loc[f, 'pronostico']:.2f}%\n95%: [{banda_pi.loc[f, 'li_95']:.2f}, "
                        f"{banda_pi.loc[f, 'ls_95']:.2f}]",
                        xy=(f, pi.loc[f, 'pronostico']), xytext=(-90, -95) if f == dic[0] else (-70, 75),
                        textcoords='offset points', fontsize=8.5, ha='center',
                        arrowprops=dict(arrowstyle='-', color=g.CHARCOAL, lw=0.7),
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
        if etiquetas_simples:
            h_, l_ = ax.get_legend_handles_labels()
            nuevos = {'Intervalo al 95%': '95 de cada 100 escenarios', 'Intervalo al 80%': '80 de cada 100',
                      'Intervalo al 50%': '50 de cada 100', 'Observado': 'Inflación observada',
                      'Pronóstico': 'Pronóstico central'}
            ax.legend(h_, [nuevos.get(t, t) for t in l_], loc='upper left', ncol=2)
        else:
            ax.legend(loc='upper left', ncol=2)

    fig, ax = g.figura('Pronóstico de la inflación interanual: gráfica de abanico',
                       f'Variación anual del INPC en %; {nombre}; intervalos {metodo} al 50, 80 y 95%', figsize=(11, 5.6))
    abanico_inflacion(ax)
    salto = pi.index[pi['denominador'] == 'pronosticado']
    g.guardar(fig, '10_abanico_inflacion',
              nota='Nota: hasta h = 12 el denominador INPC(t−12) es observado; '
                   + (f'en {", ".join(g.fecha_es(f) for f in salto)} también es pronóstico (intervalo exacto en log con '
                      'la covarianza de e(h) y e(h−12)).' if len(salto) else ''))

    if comparacion_boot is not None:
        fig, ax = g.figura('Inflación interanual: intervalos normales contra bootstrap',
                           f'Intervalos al 95%; {nombre}; {cfg.R_BOOTSTRAP:,} trayectorias bootstrap y '
                           f'{cfg.B_REESTIMACION} × {cfg.R_POR_REESTIMACION} con reestimación', figsize=(11, 5.2))
        fechas = pi.index
        ax.fill_between(fechas, pi['li_95'], pi['ls_95'], color=g.TEAL, alpha=0.25, lw=0, label='Normal (pesos ψ) al 95%')
        ax.plot(fechas, pi['pronostico'], color=g.GOLD, lw=2.2, label='Pronóstico (mediana)')
        for col, color, ls, etiqueta in [('boot', g.NAVY, '--', 'Bootstrap de residuos'),
                                         ('reest', g.BLUE, ':', 'Bootstrap con reestimación')]:
            ax.plot(fechas, comparacion_boot[f'{col}_li_95'].values, color=color, ls=ls, lw=1.4, label=etiqueta)
            ax.plot(fechas, comparacion_boot[f'{col}_ls_95'].values, color=color, ls=ls, lw=1.4)
        ax.axhline(cfg.META, color=g.CHARCOAL, lw=0.8, ls=':')
        ax.set_ylabel('Inflación anual (%)')
        ax.set_xlabel('Mes')
        g.eje_fechas(ax, 1)
        ax.legend(loc='upper left', ncol=2)
        ult = comparacion_boot.iloc[-1]
        g.guardar(fig, '10_bootstrap_comparacion',
                  nota=f"Nota: ancho del 95% en {g.fecha_es(fechas[-1])}: normal {ult['normal_ancho_95']:.2f} pp, bootstrap "
                       f"{ult['boot_ancho_95']:.2f} pp, con reestimación {ult['reest_ancho_95']:.2f} pp.")

    #=== Gráficas de resumen (lenguaje sencillo) =============
    pi_todo = df['inflacion'].loc[cfg.INICIO_MODELO:]
    fig, ax = g.figura('La inflación en México desde 2015', 'Variación anual del índice de precios, en %',
                       figsize=(11, 5))
    ax.axhspan(*cfg.BANDA_META, color=g.GRID_GRIS, alpha=0.7, lw=0, zorder=0, label='Rango objetivo de Banxico (2% a 4%)')
    ax.axhline(cfg.META, color=g.CHARCOAL, lw=1, ls=':', label='Meta: 3%')
    ax.plot(pi_todo.index, pi_todo, color=g.NAVY, lw=2, label='Inflación anual')
    for f, txt, dxy in [('2017-01-01', 'Alza de gasolinas\n(ene-17)', (-75, 45)),
                        ('2020-04-01', 'Pandemia\n(abr-20)', (55, -22)), ('2022-09-01', 'Máximo de 2022', (0, 18))]:
        f = pd.Timestamp(f)
        ax.annotate(txt, xy=(f, pi_todo[f]), xytext=dxy, textcoords='offset points', ha='center', fontsize=8.5,
                    arrowprops=dict(arrowstyle='-', color=g.CHARCOAL, lw=0.7))
    ax.set_ylim(1.0, None)
    ax.set_ylabel('Inflación anual (%)')
    ax.legend(loc='upper left')
    g.eje_fechas(ax, 12)
    g.guardar(fig, '10_resumen_historia')

    d_mes = parametros[mes].reset_index(drop=True)
    fig, ax = g.figura('Cada mes tiene su propio ritmo de precios',
                       'Aumento promedio de los precios en cada mes del año, en %', figsize=(10, 4.6))
    colores = np.where(d_mes['estimacion'] < 0, g.RED, g.NAVY)
    ax.bar(g.MESES, d_mes['estimacion'], color=colores, width=0.65)
    for i, v in enumerate(d_mes['estimacion']):
        ax.annotate(f'{v:.2f}', xy=(i, v), xytext=(0, 3 if v >= 0 else -11), textcoords='offset points', ha='center',
                    fontsize=8.5)
    ax.axhline(0, color=g.CHARCOAL, lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.08, hi + 0.04)
    ax.set_ylabel('Cambio mensual de precios (%)')
    g.guardar(fig, '10_resumen_meses')

    fig, ax = g.figura('¿Hacia dónde va la inflación?', 'Inflación anual en %; pronóstico de dic-26 a dic-27',
                       figsize=(11, 5.6))
    abanico_inflacion(ax, etiquetas_simples=True)
    g.guardar(fig, '10_resumen_abanico')

    fijo = pd.read_csv(cfg.DIR_TABLAS / '09_origen_fijo.csv', parse_dates=['fecha'], index_col='fecha',
                       encoding='utf-8-sig')
    fig, ax = g.figura('¿Qué tan bien le fue al método en 2026?',
                       'Inflación anual en %; pronóstico hecho con datos hasta nov-25 contra lo que ocurrió', figsize=(11, 5))
    ax.fill_between(fijo.index, fijo['li_95_pi'], fijo['ls_95_pi'], color=g.TEAL, alpha=0.25, lw=0,
                    label='Rango del pronóstico (95 de cada 100 escenarios)')
    ax.plot(fijo.index, fijo['pronostico_pi'], color=g.GOLD, lw=2.2, label='Pronóstico hecho en nov-25')
    ax.plot(fijo.index, fijo['inflacion_obs'], color=g.NAVY, lw=2, marker='o', ms=5, label='Lo que ocurrió')
    ax.axhline(fijo['paseo_aleatorio'].iloc[0], color=g.CHARCOAL, lw=1.2, ls='--',
               label='Suponer que se queda igual que en nov-25')
    ax.set_ylabel('Inflación anual (%)')
    ax.legend(loc='upper left', ncol=2)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.25 * (hi - lo))
    g.eje_fechas(ax, 1)
    g.guardar(fig, '10_resumen_validacion')

    print(f'Paso 10 listo: {nombre_modelo(res.spec)} con n = {res.nobs}; fallan {detalle["fallas"]} supuestos: {fallan_ref}')
    print(pd.Series(resumen).to_string())
    print(parametros[['parametro', 'estimacion', 'ee', 'valor_p', 'efecto_pct_estimacion', 'anual_pct']].round(4).to_string())
    print(f'Ancla anual de las δ: {ancla:.2f}%')
    print(final[['inpc_pronostico', 'inpc_li_95', 'inpc_ls_95', 'inflacion_pronostico', 'inflacion_li_95',
                 'inflacion_ls_95']].round(3).to_string())
    print(a_mano.round(4).to_string(index=False))
    print(v13.round(4).to_string() if v13 is not None else '')
    print(f"Comprobación: máx |Δψ| = {comprobacion['dif_psi'].abs().max():.2e}, "
          f"máx |Δw| = {comprobacion['dif_w'].abs().max():.2e}")
    print(alternativas.round(3).T.to_string())
