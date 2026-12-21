"""Paso 7. Análisis de intervención con el modelo final (Guerrero, cap. 7): errores de pronóstico desde
I - 1, estadístico C, comparación de formas del cuadro 7.1 para el gasolinazo y la pandemia, revisión
de la deriva en 2021-2023, identificación con la serie corregida, estimación con prueba de Wald y los
ocho supuestos del modelo con intervención (entrenamiento).

Las formas se ordenan por: (1) coherencia con el evento (el efecto acumulado tiene el signo económico del
evento en todos los meses, y es permanente o transitorio según lo que muestran los errores desde I - 1),
(2) todos los ω significativos, (3) menos atípicos y (4) menor BIC."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import importlib
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import (FORMAS_ES, ajustar, correlaciones, criterios, especificacion, evaluar_formas,
                           exog_intervenciones, filtrar, guardar_decisiones, guardar_tabla, muestras, nombre_modelo,
                           pronostico, requiere, residuos, tabla_parametros, transformar, variable_intervencion,
                           verificar)

identificacion = importlib.import_module('04_identificacion')
verificacion = importlib.import_module('06_verificacion')


#=== Funciones ===============================================
def errores_desde(res, y, fecha, H):
    """Errores de pronóstico a h = 1..H pasos desde I - 1, con los parámetros del modelo base y la
    información hasta I - 1 (Guerrero, sección 7.2: la forma de los errores sugiere la del efecto)."""
    I = pd.Timestamp(fecha)
    y_previo = y.loc[:I - pd.DateOffset(months=1)]
    fc = pronostico(filtrar(y_previo, res.spec, res.params), y_previo, H)
    obs = y.reindex(fc.index)
    return pd.DataFrame({'h': fc['h'], 'observado': obs, 'pronostico': fc['pronostico_t'],
                         'error': obs - fc['pronostico_t'], 'ee': fc['ee_t']})


def trayectoria_evento(interv, omegas, anio, indice):
    """Efecto acumulado de las intervenciones de un evento (las de ese año) sobre ℓ_t."""
    total = np.zeros(len(indice))
    for i, w in zip(interv, omegas):
        if i['fecha'][:4] == anio:
            total += w * variable_intervencion(indice, i['fecha'], i['forma'], i.get('delta'), i.get('fin'))
    return total


def persistencia(errores, signo):
    """Forma que sugieren los errores desde I - 1: 'permanente' si los H errores quedan del lado del
    signo del evento (el nivel no regresa) y 'transitorio' si vuelven a cero o cambian de signo."""
    return 'permanente' if (signo * errores['error'] > 0).all() else 'transitorio'


def coherente(interv, omegas, clase):
    """El efecto acumulado de cada evento tiene su signo económico en todos los meses revisados, no es
    nulo en el mes del evento y su persistencia coincide con la de los errores desde I - 1 (permanente si
    a los MESES_COHERENCIA meses conserva al menos la cuarta parte de su efecto máximo)."""
    for anio, signo in cfg.SIGNO_EVENTO.items():
        inicio = min(pd.Timestamp(i['fecha']) for i in interv if i['fecha'][:4] == anio)
        indice = pd.date_range(inicio, periods=cfg.MESES_COHERENCIA, freq='MS')
        tray = signo * trayectoria_evento(interv, omegas, anio, indice)
        if tray[0] <= 0 or tray.min() < -1e-6:
            return False
        permanente = tray[-1] >= 0.25 * tray.max()
        if permanente != (clase[anio] == 'permanente'):
            return False
    return True


def describir(interv, anio):
    """Texto de las formas de un evento: 'escalón abr-20 + pulso may-20'."""
    return ' + '.join(f"{FORMAS_ES[i['forma']]} {g.fecha_es(pd.Timestamp(i['fecha']))}" for i in interv
                      if i['fecha'][:4] == anio)


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'spec_base', 'atipicos_base')
    lam = dec['lambda_']
    _, z_train, _, _ = muestras()
    y = transformar(z_train, lam)
    base = ajustar(y, dec['spec_base'])
    s2_base = base.params['sigma2']

    # Errores desde I - 1 y estadístico C con el modelo base. Los parámetros son los de todo el
    # entrenamiento: con 12 medias mensuales, antes de 2017 solo hay 23 cambios mensuales.
    eventos = {'2017-01-01': 'Gasolinazo', '2020-04-01': 'Pandemia'}
    errores, pruebas_C = {}, []
    for f, nombre in eventos.items():
        errores[f] = errores_desde(base, y, f, cfg.H_INTERVENCION)
        C = pruebas.estadistico_C(residuos(base).loc[f:].iloc[:cfg.H_INTERVENCION], s2_base, cfg.ALPHA)
        pruebas_C.append({'evento': nombre, 'fecha': f, **C, 'decision': pruebas.decision(C['rechaza'], cfg.ALPHA),
                          'persistencia': persistencia(errores[f], cfg.SIGNO_EVENTO[f[:4]])})
    clase = {c['fecha'][:4]: c['persistencia'] for c in pruebas_C}

    # Todas las combinaciones de una forma del gasolinazo y una de 2020, en paralelo
    combinaciones = [g17 + g20 for g17, g20 in itertools.product(cfg.FORMAS_GASOLINAZO, cfg.FORMAS_PANDEMIA)]
    with ProcessPoolExecutor(max_workers=cfg.NUCLEOS) as ex:
        salida = list(ex.map(evaluar_formas, [y] * len(combinaciones), [dec['spec_base']] * len(combinaciones),
                             [[f for f, _ in c] for c in combinaciones], [[fm for _, fm in c] for c in combinaciones]))
    formas = pd.DataFrame(salida)
    formas['gasolinazo'] = [describir(s['intervenciones'], '2017') for s in formas['spec']]
    formas['pandemia'] = [describir(s['intervenciones'], '2020') for s in formas['spec']]
    formas['coherente'] = [coherente(s['intervenciones'], w, clase) for s, w in zip(formas['spec'], formas['omegas_lista'])]
    formas['efecto_pct'] = ['; '.join(f'{100 * np.expm1(w / cfg.ESCALA_LOG):+.2f}%' for w in ws) for ws in formas['omegas_lista']]
    formas = formas.sort_values(['coherente', 'omegas_significativos', 'n_atipicos', 'BIC'],
                                ascending=[False, False, True, True]).reset_index(drop=True)
    elegida = formas.loc[0]
    spec_int = elegida['spec']

    # Vistas para el reporte: formas de 2020 con la forma elegida del gasolinazo, y al revés
    cols = ['gasolinazo', 'pandemia', 'omegas', 'efecto_pct', 'deltas', 'coherente', 'omegas_significativos', 'sigma_a',
            'max_abs_e', 'n_atipicos', 'AIC', 'BIC']
    ninguna = {'gasolinazo': 'ninguna', 'pandemia': 'ninguna', 'omegas': '', 'efecto_pct': '', 'deltas': '',
               'coherente': np.nan, 'omegas_significativos': np.nan, 'sigma_a': np.sqrt(s2_base),
               'max_abs_e': pruebas.atipicos(residuos(base), cfg.UMBRAL_ATIPICO)['estandarizado'].abs().max(),
               'n_atipicos': len(dec['atipicos_base']), **{k: criterios(base)[k] for k in ('AIC', 'BIC')}}
    formas_2020 = pd.concat([pd.DataFrame([ninguna]), formas.loc[formas['gasolinazo'] == elegida['gasolinazo'], cols]])
    formas_2017 = formas.loc[formas['pandemia'] == elegida['pandemia'], cols]

    # Deriva: ¿los residuos de 2021-2023 tienen media positiva? Solo si la tienen se evalúa una intervención
    res_int = ajustar(y, spec_int)
    ini, fin = cfg.PERIODO_DERIVA
    a_per = residuos(res_int).loc[ini:fin]
    t_der = pruebas.prueba_t_media(a_per, cfg.ALPHA)
    hay_deriva = bool(t_der['rechaza'] and t_der['media'] > 0)
    deriva = pd.DataFrame([{'periodo': f'{ini[:7]} a {fin[:7]}', 'n': t_der['n'], 'media_residuos': t_der['media'],
                            't': t_der['t'], 'valor_p': t_der['valor_p'], 'positivos_%': 100 * (a_per > 0).mean(),
                            'evidencia': hay_deriva, 'decision': pruebas.decision(t_der['rechaza'], cfg.ALPHA)}])
    res_sin_deriva = res_int
    if hay_deriva:
        # Mismo procedimiento que con los otros eventos: errores desde I - 1 y estadístico C con el modelo
        # sin la deriva, ω significativo y positivo, atípicos y BIC
        errores[ini] = errores_desde(res_int, y, ini, len(pd.date_range(ini, fin, freq='MS')))
        C = pruebas.estadistico_C(residuos(res_int).loc[ini:].iloc[:cfg.H_INTERVENCION], res_int.params['sigma2'],
                                  cfg.ALPHA)
        pruebas_C.append({'evento': 'Deriva 2021–2023', 'fecha': ini, **C, 'decision': pruebas.decision(C['rechaza'], cfg.ALPHA),
                          'persistencia': persistencia(errores[ini], +1)})
        spec_d = especificacion(**dict(spec_int, intervenciones=spec_int['intervenciones']
                                       + [{'fecha': ini, 'forma': 'deriva', 'fin': fin}]))
        res_d = ajustar(y, spec_d)
        par_d = tabla_parametros(res_d)
        w_d = par_d[par_d['parametro'].str.contains('deriva')].iloc[0]
        det_sin, det_con = verificar(res_int)[1], verificar(res_d)[1]
        adopta = bool(w_d['significativo']) and w_d['estimacion'] > 0 and criterios(res_d)['BIC'] < criterios(res_int)['BIC']
        deriva = deriva.assign(omega_deriva=w_d['estimacion'], ee_deriva=w_d['ee'], p_deriva=w_d['valor_p'],
                               BIC_con=criterios(res_d)['BIC'], BIC_sin=criterios(res_int)['BIC'],
                               atipicos_con=det_con['n_atipicos'], atipicos_sin=det_sin['n_atipicos'],
                               fallas_con=det_con['fallas'], fallas_sin=det_sin['fallas'],
                               BP_p_con=det_con['BP_p'], BP_p_sin=det_sin['BP_p'], adopta=adopta)
        if adopta:
            spec_int, res_int = res_d.spec, res_d

    # Serie corregida: identificación con FAC y FACP (Bartlett) y estimaciones por momentos
    x = exog_intervenciones(y.index, res_int.spec['intervenciones'])
    efectos = x * res_int.params[x.columns].values
    w_corr = identificacion.serie_sin_medias(y, efectos.sum(axis=1))
    fac_corr = pruebas.fac_facp(w_corr, cfg.REZAGOS_FAC_REF, cfg.ALPHA)
    momentos_corr = pruebas.estimaciones_momentos(fac_corr['fac'].values)

    # Estimación con intervención: parámetros con prueba de Wald y efecto de cada ω sobre el INPC
    parametros = tabla_parametros(res_int)
    omega = parametros['parametro'].str.startswith('ω')
    for c_ in ('estimacion', 'li', 'ls'):
        parametros.loc[omega, f'efecto_pct_{c_}'] = 100 * np.expm1(parametros.loc[omega, c_] / cfg.ESCALA_LOG)
    mes = parametros['parametro'].str.startswith('δ mes')
    parametros.loc[mes, 'anual_pct'] = 100 * np.expm1(12 * parametros.loc[mes, 'estimacion'] / cfg.ESCALA_LOG)
    cociente = float(np.sqrt(res_int.params['sigma2'] / s2_base))

    #=== Resultados ==========================================
    guardar_tabla(pd.DataFrame(pruebas_C), '07_estadistico_C', index=False)
    guardar_tabla(pd.concat(errores, names=['evento', 'fecha']), '07_errores_pronostico')
    guardar_tabla(formas.drop(columns=['spec', 'omegas_lista']), '07_comparacion_formas', index=False)
    guardar_tabla(formas_2020, '07_formas_2020', index=False)
    guardar_tabla(formas_2017, '07_formas_2017', index=False)
    guardar_tabla(deriva, '07_deriva', index=False)
    guardar_tabla(fac_corr, '07_fac_facp_corregida', index=False)
    guardar_tabla(momentos_corr, '07_momentos', index=False)
    guardar_tabla(parametros, '07_parametros', index=False)
    guardar_tabla(pd.DataFrame([{'modelo': nombre_modelo(res_int.spec), 'sigma2_a': res_int.params['sigma2'],
                                 **criterios(res_int), 'cociente_sigma': cociente}]), '07_criterios', index=False)
    guardar_tabla(correlaciones(res_int), '07_correlaciones')
    resumen, detalle, atip = verificacion.guardar_verificacion(res_int, '07', 'Modelo final con intervenciones: '
                                                               'diagnóstico de residuos', ', entrenamiento')
    guardar_decisiones(spec_final=res_int.spec, modelo_final=cfg.MODELO_FINAL, cociente_sigma=cociente,
                       forma_gasolinazo=elegida['gasolinazo'], forma_pandemia=elegida['pandemia'], persistencia=clase,
                       deriva_evidencia=hay_deriva, fallas_entrenamiento=int(detalle['fallas']))

    #=== Gráficas ============================================
    # Errores desde I - 1: su forma sugiere la del efecto
    nombres = dict(eventos, **({ini: 'Deriva 2021–2023'} if ini in errores else {}))
    fig, axes = g.figura('Errores de pronóstico desde el mes previo a cada evento',
                         f'Observado menos pronóstico de ℓₜ = 100 log Zₜ (≈ % del INPC); modelo sin esa intervención y con '
                         'información hasta I − 1', 1, len(nombres), figsize=(5.4 * len(nombres), 4.6))
    for ax, (f, nombre), C in zip(axes, nombres.items(), pruebas_C):
        e = errores[f]
        ax.fill_between(e['h'], -1.96 * e['ee'], 1.96 * e['ee'], color=g.TEAL, alpha=0.15, lw=0, label='±1.96 ee')
        ax.axhline(0, color=g.CHARCOAL, lw=0.8)
        fuera = e['error'].abs() > 1.96 * e['ee']
        ax.plot(e['h'], e['error'], color=g.NAVY, lw=1.2)
        ax.scatter(e['h'], e['error'], color=np.where(fuera, g.RED, g.NAVY), s=30, zorder=3)
        ax.set_title(f'{nombre}: I = {g.fecha_es(pd.Timestamp(f))}')
        ax.text(0.02, 0.04, f"C = {C['C']:.2f} {'>' if C['rechaza'] else '≤'} χ²₍{C['H']}₎ = {C['critico']:.2f}",
                transform=ax.transAxes, fontsize=8.5)
        ax.set_xlabel('Pasos después de I − 1 (h)')
        ax.set_ylabel('Error (≈ % del INPC)')
        ax.set_xticks(e['h'][::1 if len(e) <= 12 else 6])
        ax.legend(loc='upper right' if nombre != 'Deriva 2021–2023' else 'upper left')
    g.guardar(fig, '07_errores_intervencion',
              nota='Nota: en rojo los errores fuera de ±1.96 errores estándar. C = Σ eₜ(1)² / σ̂²ₐ con H = '
                   f'{cfg.H_INTERVENCION} meses (Guerrero, 7.2); H0: el evento no tuvo efecto.')

    # Cambio mensual observado y corregido, y efecto de cada intervención sobre el nivel
    fig, (ax1, ax2) = g.figura('Cambio mensual del INPC observado y corregido, y efecto de las intervenciones',
                               f'ℓₜ = 100 log Zₜ (≈ %); {nombre_modelo(res_int.spec, corto=True)} con intervenciones, '
                               'entrenamiento', 2, 1, figsize=(11, 7.4), sharex=True, gridspec_kw={'height_ratios': [1.6, 1]})
    ax1.plot(y.index, y.diff(), color=g.NAVY, lw=1.1, label='∇ℓₜ observado')
    ax1.plot(y.index, (y - efectos.sum(axis=1)).diff(), color=g.TEAL, lw=1.1,
             label='∇ℓₜ corregido (sin el efecto de las intervenciones)')
    ax1.axhline(0, color=g.CHARCOAL, lw=0.7)
    ax1.set_ylabel('Cambio mensual (≈ %)')
    ax1.legend(loc='lower left')
    # Etiquetas escalonadas para que no se encimen las de fechas cercanas (abr-20 y ene-21)
    for k, (i, col, color) in enumerate(zip(res_int.spec['intervenciones'], efectos.columns, [g.GOLD, g.BLUE, g.TEAL, g.NAVY])):
        f = pd.Timestamp(i['fecha'])
        for ax in (ax1, ax2):
            ax.axvline(f, color=g.RED, lw=1, ls='--')
        w = res_int.params[col]
        forma = FORMAS_ES[i['forma']] + (f", δ = {i['delta']:.2f}" if 'delta' in i else '')
        efecto = (f'{w:+.2f} pp al mes' if i['forma'] == 'deriva'
                  else f'{100 * np.expm1(w / cfg.ESCALA_LOG):+.2f}% en el INPC')
        ax1.annotate(f"{g.fecha_es(f)}: {forma}\nω = {w:+.3f} ({efecto})",
                     xy=(f, 0.98 - 0.11 * k), xycoords=('data', 'axes fraction'), xytext=(5, 0),
                     textcoords='offset points', va='top', fontsize=8, color=g.RED,
                     bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1))
        ax2.step(efectos.index, efectos[col], where='post', lw=1.6, color=color,
                 label=f"{g.fecha_es(f)} ({FORMAS_ES[i['forma']]})")
    ax2.axhline(0, color=g.CHARCOAL, lw=0.7)
    ax2.set_ylabel('Efecto εₜ (≈ %)')
    ax2.set_title('Efecto estimado de cada intervención sobre el nivel del INPC')
    ax2.set_xlabel('Mes')
    ax2.legend(loc='upper left', ncol=3)
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi + 0.55 * (hi - lo))           # espacio arriba para las etiquetas
    g.eje_fechas(ax2, 12)
    g.guardar(fig, '07_efectos_intervencion',
              nota='Nota: las líneas rojas marcan las fechas de intervención. El efecto se estima junto con el modelo '
                   'por máxima verosimilitud (Guerrero, ec. 7.1.12).')

    identificacion.grafica_identificacion(fac_corr, len(w_corr), '∇ℓₜ corregido menos sus medias mensuales',
                                          '07_fac_facp_corregida', 'Autocorrelación contra el rezago k en meses, '
                                          'entrenamiento, sin el efecto de las intervenciones; bandas al 95%')

    # Medias mensuales estimadas: el patrón estacional determinista
    pm = parametros[mes].reset_index(drop=True)
    fig, ax = g.figura('Inflación mensual media de cada mes calendario',
                       'Estimación de δⱼ en % mensual (≈ 100 ∇log Zₜ), con intervalo al 95%; modelo final, entrenamiento',
                       figsize=(10.5, 5))
    colores = np.where(pm['significativo'].astype(bool), g.NAVY, g.GOLD)
    ax.bar(range(12), pm['estimacion'], color=colores, width=0.65)
    ax.errorbar(range(12), pm['estimacion'], yerr=[pm['estimacion'] - pm['li'], pm['ls'] - pm['estimacion']], fmt='none',
                ecolor=g.CHARCOAL, elinewidth=1, capsize=3)
    media = pm['estimacion'].mean()
    ax.axhline(media, color=g.TEAL, lw=1.4, ls='--', label=f'Promedio de los 12 meses: {media:.3f}%')
    ax.axhline(0, color=g.CHARCOAL, lw=0.8)
    for j, v in enumerate(pm['estimacion']):
        ax.annotate(f'{v:.2f}', xy=(j, max(v, 0)), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(range(12), [m.capitalize() for m in g.MESES])
    ax.set_ylabel('Inflación mensual media (%)')
    ax.legend(loc='upper center')
    ax.grid(axis='x', visible=False)
    g.guardar(fig, '07_medias_mensuales',
              nota='Nota: en dorado los meses cuya media no es distinta de cero al 5% (abril y mayo: tarifas eléctricas de '
                   'temporada cálida).')

    # Residuos de 2021-2023: ¿cambió la deriva?
    a = residuos(res_int)
    fig, ax = g.figura('Residuos en 2021–2023: ¿la inflación de fondo cambió durante el choque inflacionario?',
                       'Residuos âₜ (≈ % mensual) del modelo final con intervenciones, entrenamiento', figsize=(11, 4.4))
    ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin) + pd.DateOffset(months=1), color=g.GRID_GRIS, alpha=0.8, lw=0)
    ax.bar(a.index, a, width=25, color=np.where(a > 0, g.NAVY, g.TEAL))
    ax.hlines(t_der['media'], pd.Timestamp(ini), pd.Timestamp(fin), color=g.GOLD, lw=2.2,
              label=f"Media {ini[:4]}–{fin[:4]} = {t_der['media']:+.3f} (t = {t_der['t']:.2f}, p = {t_der['valor_p']:.3f})")
    ax.axhline(0, color=g.CHARCOAL, lw=0.7)
    ax.set_ylabel('Residuo')
    ax.set_xlabel('Mes')
    ax.legend(loc='upper left')
    g.eje_fechas(ax, 12)
    g.guardar(fig, '07_residuos_deriva',
              nota='Nota: sombreado = periodo revisado. Prueba t de media cero de los residuos del periodo (H0: media 0); '
                   'solo con evidencia de residuos positivos se evalúa una intervención en la deriva.')

    print('Paso 7 listo.')
    print(pd.DataFrame(pruebas_C)[['evento', 'C', 'critico', 'valor_p', 'persistencia']].round(3).to_string(index=False))
    print(formas[['gasolinazo', 'pandemia', 'omegas', 'coherente', 'omegas_significativos', 'n_atipicos', 'BIC']]
          .head(12).to_string())
    print(deriva.round(3).to_string(index=False))
    print(parametros.round(4).to_string(index=False))
    print(f'Cociente σ: {cociente:.3f}')
    print(pd.Series(resumen).to_string())
