"""Paso 9. Validación del modelo final en los últimos 12 meses (dic-25 a nov-26) y revisión de
sobreajuste. Validación: origen fijo y origen móvil (reestimando en cada origen), RMSE, MAE, cobertura
al 95% y U de Theil contra el paseo aleatorio de la inflación interanual por horizonte, con los errores
de abr-may y jun-sep por separado. Sobreajuste (como en el reporte del FIX): (1) un parámetro más
(AR(2) y ARMA(1,1)) con prueba de Wald, (2) razón de verosimilitudes, (3) error dentro contra fuera de
la muestra y (4) estabilidad de los parámetros al agregar datos."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
from utils import graficas as g
from utils.modelos import (ajustar, bootstrap, bootstrap_reestimacion, criterios, especificacion, guardar_decisiones,
                           guardar_tabla, inflacion_bootstrap, inflacion_pronostico, intervalos, intervalos_bootstrap,
                           muestras, nombre_modelo, parametros_hasta, pronosticar_desde, pronostico, requiere,
                           tabla_parametros, transformar)


#=== Funciones ===============================================
def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def errores(obs, pron):
    e = np.asarray(obs) - np.asarray(pron)
    return {'RMSE': rmse(e), 'MAE': float(np.mean(np.abs(e))), 'sesgo': float(np.mean(e))}


def cobertura(obs, li, ls):
    return 100 * float(np.mean((np.asarray(obs) >= np.asarray(li)) & (np.asarray(obs) <= np.asarray(ls))))


def con_orden(spec, orden):
    """Misma especificación (intervenciones e indicadoras) con otro orden ARMA regular."""
    return especificacion(orden, spec['estacional'], spec['constante'], spec['intervenciones'], spec.get('mensuales'))


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'spec_final', 'modelo_final', 'usar_bootstrap')
    lam = dec['lambda_']
    spec = dec['spec_final']
    z, z_train, z_valid, df = muestras()
    z_hist = df['inpc']                           # incluye 2014 para los denominadores de la inflación
    pi_obs = df['inflacion']
    H = len(z_valid)
    y_train = transformar(z_train, lam)
    nombre = nombre_modelo(spec, corto=True)

    # Modelos que se pronostican con origen móvil: el final y los dos de sobreajuste
    modelos = {cfg.MODELO_FINAL: spec, **{k: con_orden(spec, o) for k, o in cfg.SOBREAJUSTE.items()}}
    origenes = [z_train.index[-1] + pd.DateOffset(months=o) for o in range(H)]
    trabajos = [(k, o) for k in modelos for o in origenes]
    fines = pd.date_range(cfg.INICIO_ESTABILIDAD, z.index[-1], freq='MS')

    # Origen móvil (en cada mes se agrega el dato, se reestima y se pronostica lo que resta; el primer
    # origen es el origen fijo) y estabilidad (reestimación con muestras crecientes), todo en paralelo
    with ProcessPoolExecutor(max_workers=cfg.NUCLEOS) as ex:
        f_movil = ex.map(pronosticar_desde, [z.loc[:o] for _, o in trabajos], [modelos[k] for k, _ in trabajos],
                         [lam] * len(trabajos), [H - origenes.index(o) for _, o in trabajos], [z_hist] * len(trabajos))
        f_estab = ex.map(parametros_hasta, [z.loc[:f] for f in fines], [spec] * len(fines), [lam] * len(fines))
        salida, estab = list(f_movil), list(f_estab)

    bloques = []
    for (k, o), (inpc, pi) in zip(trabajos, salida):
        b = inpc.join(pi, rsuffix='_pi').reset_index()
        b.insert(0, 'origen', o)
        b.insert(0, 'modelo', k)
        bloques.append(b)
    movil = pd.concat(bloques, ignore_index=True)
    movil['observado'] = movil['fecha'].map(z_valid)
    movil['inflacion_obs'] = movil['fecha'].map(pi_obs)
    movil['paseo_aleatorio'] = movil['origen'].map(pi_obs)     # paseo aleatorio: π(T+h) = π(T)
    movil['error_inpc'] = movil['observado'] - movil['pronostico']
    movil['error_pi'] = movil['inflacion_obs'] - movil['pronostico_pi']
    movil['error_pa'] = movil['inflacion_obs'] - movil['paseo_aleatorio']
    movil['error_log'] = cfg.ESCALA_LOG * np.log(movil['observado'] / movil['pronostico'])   # error en ℓ_t
    movil['dentro_95_pi'] = (movil['inflacion_obs'] >= movil['li_95_pi']) & (movil['inflacion_obs'] <= movil['ls_95_pi'])
    movil['dentro_95_inpc'] = (movil['observado'] >= movil['li_95']) & (movil['observado'] <= movil['ls_95'])
    ref = movil[movil['modelo'] == cfg.MODELO_FINAL]
    fijo = ref[ref['origen'] == origenes[0]].set_index('fecha')
    un_paso = ref[ref['h'] == 1].set_index('fecha')

    # Errores por horizonte con origen móvil; U de Theil = RMSE del modelo / RMSE del paseo aleatorio
    por_h = ref.groupby('h').agg(
        n=('error_pi', 'size'), RMSE_pi=('error_pi', rmse), MAE_pi=('error_pi', lambda e: e.abs().mean()),
        sesgo_pi=('error_pi', 'mean'), cobertura_95_pi=('dentro_95_pi', lambda d: 100 * d.mean()),
        RMSE_paseo=('error_pa', rmse), MAE_paseo=('error_pa', lambda e: e.abs().mean()),
        RMSE_inpc=('error_inpc', rmse))
    por_h['U_Theil'] = por_h['RMSE_pi'] / por_h['RMSE_paseo']
    por_h['error_fijo_pi'] = fijo.set_index('h')['error_pi']
    por_h['pronostico_fijo_pi'] = fijo.set_index('h')['pronostico_pi']
    por_h['observado_pi'] = fijo.set_index('h')['inflacion_obs']

    # Resumen: origen fijo (h = 1 a 12) y origen móvil a un paso, en INPC e inflación
    filas = []
    for validacion, t in [('Origen fijo (h = 1 a 12)', fijo), ('Origen móvil (h = 1)', un_paso)]:
        m_pi, pa = errores(t['inflacion_obs'], t['pronostico_pi']), errores(t['inflacion_obs'], t['paseo_aleatorio'])
        filas += [{'modelo': cfg.MODELO_FINAL, 'validacion': validacion, 'escala': 'INPC (puntos)',
                   **errores(t['observado'], t['pronostico']), 'cobertura_95': cobertura(t['observado'], t['li_95'], t['ls_95'])},
                  {'modelo': cfg.MODELO_FINAL, 'validacion': validacion, 'escala': 'Inflación (pp)', **m_pi,
                   'cobertura_95': cobertura(t['inflacion_obs'], t['li_95_pi'], t['ls_95_pi']),
                   'U_Theil': m_pi['RMSE'] / pa['RMSE']},
                  {'modelo': 'Paseo aleatorio', 'validacion': validacion, 'escala': 'Inflación (pp)', **pa}]
    tabla_errores = pd.DataFrame(filas)

    # Errores en abr-may y jun-sep de 2026 por separado
    filas = []
    for ventana, (ini, fin) in cfg.VENTANAS_ERROR.items():
        for validacion, t in [('Origen fijo', fijo), ('Origen móvil (h = 1)', un_paso)]:
            t = t.loc[ini:fin]
            for modelo, e in [(cfg.MODELO_FINAL, t['error_pi']), ('Paseo aleatorio', t['error_pa'])]:
                filas.append({'ventana': ventana, 'validacion': validacion, 'modelo': modelo, 'n': len(e),
                              'RMSE_pi': rmse(e), 'error_medio_pi': e.mean()})
    ventanas = pd.DataFrame(filas)

    # Sobreajuste (1) y (2): el parámetro agregado con prueba de Wald y la razón de verosimilitudes
    # LR = 2 (ℓ_ext - ℓ_Ref) ~ χ²(1) contra Ref; (3) error dentro de la muestra (σ̂_a, en ℓ_t) contra
    # fuera de la muestra (RMSE a un paso en ℓ_t con origen móvil)
    ajustes = {k: ajustar(y_train, s) for k, s in modelos.items()}
    ll_ref = ajustes[cfg.MODELO_FINAL].llf
    filas = []
    for k, res in ajustes.items():
        par = tabla_parametros(res)
        extra = par[par['parametro'].isin(['φ2', 'θ1'])]
        c = criterios(res)
        e1 = movil[(movil['modelo'] == k) & (movil['h'] == 1)]
        lr = 2 * (res.llf - ll_ref)
        filas.append({'modelo': k, 'especificacion': nombre_modelo(res.spec, corto=True),
                      'parametro_extra': extra['parametro'].iloc[0] if len(extra) else '',
                      'estimacion_extra': extra['estimacion'].iloc[0] if len(extra) else np.nan,
                      'ee_extra': extra['ee'].iloc[0] if len(extra) else np.nan,
                      'p_extra': extra['valor_p'].iloc[0] if len(extra) else np.nan,
                      'phi1': par.set_index('parametro')['estimacion'].get('φ1', np.nan),
                      'loglik': res.llf, 'LR': lr if k != cfg.MODELO_FINAL else np.nan,
                      'LR_p': stats.chi2.sf(lr, 1) if k != cfg.MODELO_FINAL else np.nan,
                      'AIC': c['AIC'], 'BIC': c['BIC'], 'sigma_a_dentro': np.sqrt(res.params['sigma2']),
                      'RMSE_fuera_log_h1': rmse(e1['error_log']), 'RMSE_pi_h1': rmse(e1['error_pi']),
                      'cobertura_95_pi_h1': 100 * e1['dentro_95_pi'].mean()})
    sobreajuste = pd.DataFrame(filas).set_index('modelo')
    sobreajuste['cociente_fuera_dentro'] = sobreajuste['RMSE_fuera_log_h1'] / sobreajuste['sigma_a_dentro']

    # Sobreajuste (4): estabilidad de los parámetros con muestras crecientes
    estabilidad = pd.concat(estab, ignore_index=True)
    ancho = estabilidad.pivot(index='fin_muestra', columns='parametro', values='estimacion')
    final_par = estabilidad[estabilidad['fin_muestra'] == fines[-1]].set_index('parametro')
    resumen_estab = pd.DataFrame({'minimo': ancho.min(), 'maximo': ancho.max(), 'rango': ancho.max() - ancho.min(),
                                  'final': final_par['estimacion'], 'ee_final': final_par['ee']})
    resumen_estab['rango_en_ee'] = resumen_estab['rango'] / resumen_estab['ee_final']
    # ¿Algún estimado sale del intervalo al 95% de la muestra completa?
    dentro = estabilidad.merge(final_par[['li', 'ls']], left_on='parametro', right_index=True, suffixes=('', '_final'))
    dentro['dentro_ic_final'] = dentro['estimacion'].between(dentro['li_final'], dentro['ls_final'])
    resumen_estab['meses_dentro_ic_final_%'] = 100 * dentro.groupby('parametro')['dentro_ic_final'].mean()
    resumen_estab = resumen_estab.reindex(final_par.index)

    # Bootstrap de robustez con origen fijo: ancho y cobertura de los intervalos al 95%
    comparacion = None
    if dec['usar_bootstrap'] or cfg.BOOTSTRAP_ROBUSTEZ:
        res = ajustes[cfg.MODELO_FINAL]
        fc_t = pronostico(res, y_train, H)
        fc = intervalos(fc_t, lam)
        pi_n = inflacion_pronostico(fc_t, fc, z_hist, lam, res.params['sigma2'])
        boot, nivel_b = intervalos_bootstrap(bootstrap(res, y_train, H, cfg.R_BOOTSTRAP, cfg.SEMILLA), lam, fc.index)
        boot_r, nivel_r = intervalos_bootstrap(bootstrap_reestimacion(res, y_train, H, cfg.B_REESTIMACION,
                                                                      cfg.R_POR_REESTIMACION, cfg.SEMILLA), lam, fc.index)
        pi_b, pi_r = (inflacion_bootstrap(s, z_hist, fc.index) for s in (nivel_b, nivel_r))
        filas = []
        for escala, obs, normal, b, r in [('INPC', z_valid, fc, boot, boot_r),
                                          ('Inflación (pp)', pi_obs.reindex(z_valid.index), pi_n, pi_b, pi_r)]:
            for metodo, t_ in [('Normal (pesos ψ)', normal), ('Bootstrap de residuos', b),
                               ('Bootstrap con reestimación', r)]:
                filas.append({'escala': escala, 'metodo': metodo, 'ancho_medio_95': (t_['ls_95'] - t_['li_95']).mean(),
                              'cobertura_95': cobertura(obs.values, t_['li_95'].values, t_['ls_95'].values)})
        comparacion = pd.DataFrame(filas)
        guardar_tabla(comparacion, '09_bootstrap_validacion', index=False)

    #=== Resultados ==========================================
    guardar_tabla(movil, '09_origen_movil', index=False)
    guardar_tabla(fijo, '09_origen_fijo')
    guardar_tabla(tabla_errores, '09_errores', index=False)
    guardar_tabla(por_h, '09_errores_por_horizonte')
    guardar_tabla(ventanas, '09_errores_ventanas', index=False)
    guardar_tabla(sobreajuste, '09_sobreajuste')
    guardar_tabla(estabilidad, '09_estabilidad', index=False)
    guardar_tabla(resumen_estab, '09_estabilidad_resumen')
    te = tabla_errores.set_index(['modelo', 'validacion', 'escala'])
    guardar_decisiones(validacion={
        f'{m} | {v} | {e}': {c: (None if pd.isna(r.get(c)) else float(r.get(c)))
                             for c in ('RMSE', 'MAE', 'cobertura_95', 'U_Theil')}
        for (m, v, e), r in te.iterrows()},
        U_por_h={int(h): float(u) for h, u in por_h['U_Theil'].items()})

    #=== Gráficas ============================================
    inicio = z_valid.index[0]
    hist = z.loc[inicio - pd.DateOffset(months=cfg.MESES_HISTORIA - H):]
    pi_hist = pi_obs.reindex(hist.index)

    def panel_abanico(ax, t, obs_hist, obs_col, pron, pre, ylabel, titulo):
        g.abanico(ax, t.index, t, cfg.NIVELES, sufijo=pre)
        ax.plot(obs_hist.index, obs_hist, color=g.NAVY, lw=1.6, label='Observado')
        ax.plot(t.index, t[pron], color=g.GOLD, lw=2, label='Pronóstico')
        fuera = (t[obs_col] < t[f'li_95{pre}']) | (t[obs_col] > t[f'ls_95{pre}'])
        ax.scatter(t.index, t[obs_col], color=np.where(fuera, g.RED, g.NAVY), s=26, zorder=4,
                   label='Observado en validación')
        g.linea_vertical(ax, inicio - pd.DateOffset(days=15), f'Inicio de la validación\n({g.fecha_es(inicio)})',
                         y=0.97, ha='right')
        ax.set_ylabel(ylabel)
        ax.set_title(titulo)
        return int(fuera.sum())

    fig, (ax1, ax2) = g.figura('Validación con origen fijo: pronóstico de 12 meses contra lo observado',
                               f'{nombre}, estimado de {g.fecha_es(z_train.index[0])} a {g.fecha_es(z_train.index[-1])}; '
                               'intervalos al 50, 80 y 95%', 2, 1, figsize=(11, 8.4), sharex=True)
    n1 = panel_abanico(ax1, fijo, hist, 'observado', 'pronostico', '', 'Índice (2Q jul 2018 = 100)', 'INPC')
    n2 = panel_abanico(ax2, fijo, pi_hist, 'inflacion_obs', 'pronostico_pi', '_pi', 'Inflación anual (%)',
                       'Inflación interanual')
    ax2.axhline(pi_obs[origenes[0]], color=g.CHARCOAL, lw=1, ls='--', label='Paseo aleatorio')
    ax1.legend(loc='upper left', ncol=2)
    ax2.legend(loc='lower left', ncol=3, fontsize=8)
    ax2.set_xlabel('Mes')
    g.eje_fechas(ax2, 3)
    g.guardar(fig, '09_abanico_validacion',
              nota=f'Nota: en rojo los datos observados fuera del intervalo al 95% (INPC: {n1}; inflación: {n2} de {H}). '
                   'La inflación usa el INPC observado de 12 meses antes como denominador.')

    fig, (ax1, ax2) = g.figura('Validación con origen móvil: pronóstico a un mes contra lo observado',
                               f'{nombre}, reestimado cada mes con el dato nuevo; intervalos al 95%',
                               2, 1, figsize=(11, 8), sharex=True)
    for ax, obs_c, pron, pre, ylabel, titulo in [
            (ax1, 'observado', 'pronostico', '', 'Índice (2Q jul 2018 = 100)', 'INPC'),
            (ax2, 'inflacion_obs', 'pronostico_pi', '_pi', 'Inflación anual (%)', 'Inflación interanual')]:
        ax.errorbar(un_paso.index, un_paso[pron], yerr=[un_paso[pron] - un_paso[f'li_95{pre}'],
                                                        un_paso[f'ls_95{pre}'] - un_paso[pron]], fmt='o',
                    color=g.GOLD, ecolor=g.TEAL, elinewidth=6, alpha=0.9, capsize=0, ms=5,
                    label='Pronóstico a un mes e intervalo al 95%')
        fuera = (un_paso[obs_c] < un_paso[f'li_95{pre}']) | (un_paso[obs_c] > un_paso[f'ls_95{pre}'])
        ax.plot(un_paso.index, un_paso[obs_c], color=g.NAVY, lw=1.4, label='Observado')
        ax.scatter(un_paso.index, un_paso[obs_c], color=np.where(fuera, g.RED, g.NAVY), s=24, zorder=4)
        ax.set_ylabel(ylabel)
        ax.set_title(titulo)
    ax1.legend(loc='upper left')
    ax2.set_xlabel('Mes pronosticado')
    g.eje_fechas(ax2, 1)
    g.guardar(fig, '09_origen_movil',
              nota=f"Nota: RMSE a un mes = {te.loc[(cfg.MODELO_FINAL, 'Origen móvil (h = 1)', 'INPC (puntos)'), 'RMSE']:.3f} "
                   f"puntos del INPC y {te.loc[(cfg.MODELO_FINAL, 'Origen móvil (h = 1)', 'Inflación (pp)'), 'RMSE']:.3f} "
                   'pp de inflación; en rojo los datos fuera del intervalo al 95%.')

    fig, (ax1, ax2) = g.figura('Error de pronóstico de la inflación interanual por horizonte',
                               f'Origen móvil, dic-25 a nov-26; {nombre}', 1, 2, figsize=(12, 5))
    h = por_h.index.values
    ax1.plot(h, por_h['RMSE_pi'], color=g.GOLD, marker='o', lw=2, label='Modelo')
    ax1.plot(h, por_h['RMSE_paseo'], color=g.NAVY, marker='s', ms=4, lw=1.4, ls='--', label='Paseo aleatorio')
    ax1.set_xticks(h, [f'{hh}\n({nn})' for hh, nn in zip(h, por_h['n'])], fontsize=8)
    ax1.set_xlabel('Horizonte h en meses (número de orígenes)')
    ax1.set_ylabel('RMSE (pp)')
    ax1.set_title('RMSE del modelo y del paseo aleatorio')
    ax1.legend(loc='upper left')
    ax2.bar(h, por_h['U_Theil'], color=np.where(por_h['U_Theil'] < 1, g.TEAL, g.RED), width=0.6)
    ax2.axhline(1, color=g.CHARCOAL, lw=1, ls='--')
    ax2.set_xticks(h)
    ax2.set_xlabel('Horizonte h (meses)')
    ax2.set_ylabel('U de Theil')
    ax2.set_title('U de Theil: menor que 1 = mejor que el paseo aleatorio')
    g.guardar(fig, '09_errores_horizonte',
              nota='Nota: U = RMSE del modelo / RMSE del paseo aleatorio π(T+h) = π(T). A horizontes largos hay pocos '
                   'orígenes (h = 12 tiene uno solo), así que esos valores son muy inestables.')

    # Estabilidad: φ1 y los ω con su intervalo al 95% conforme se agregan datos
    claves = ['φ1'] + [p for p in ancho.columns if p.startswith('ω')]
    fig, axes = g.figura('Estabilidad de los parámetros al agregar datos',
                         f'Estimación e intervalo al 95% con datos de ene-15 hasta cada mes; {nombre}',
                         2, 2, figsize=(11, 7.5), sharex=True)
    for ax, p in zip(axes.ravel(), claves):
        t = estabilidad[estabilidad['parametro'] == p].set_index('fin_muestra')
        ax.fill_between(t.index, t['li'], t['ls'], color=g.TEAL, alpha=0.25, lw=0)
        ax.plot(t.index, t['estimacion'], color=g.NAVY, lw=1.8)
        ax.axhline(0, color=g.CHARCOAL, lw=0.8)
        ax.axvline(z_train.index[-1], color=g.CHARCOAL, lw=0.8, ls=':')
        ax.set_title(p.replace('cambio temporal de deriva', 'deriva'))
        g.eje_fechas(ax, 12)
    g.guardar(fig, '09_estabilidad',
              nota='Nota: la línea punteada marca el fin del entrenamiento (nov-25). Banda: intervalo al 95% de Wald.')

    print('Paso 9 listo.')
    print(tabla_errores.round(3).to_string(index=False))
    print(por_h[['n', 'RMSE_pi', 'RMSE_paseo', 'U_Theil', 'cobertura_95_pi', 'error_fijo_pi']].round(3).to_string())
    print(ventanas.round(3).to_string(index=False))
    print(sobreajuste.round(4).T.to_string())
    print(resumen_estab.round(3).to_string())
    if comparacion is not None:
        print(comparacion.round(3).to_string(index=False))
