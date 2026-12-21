"""Paso 7. Análisis de intervención (Guerrero, cap. 7) con cada modelo finalista del Paso 6: formas
del cuadro 7.1 comparadas con la estructura de cada finalista, errores de pronóstico desde I - 1,
estadístico C, revisión de la deriva en 2021-2023 (solo modelos con constante) y verificación de
los ocho supuestos con intervención. Al final se aplica el filtro de la regla de selección."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import importlib
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import (FORMAS_ES, ajustar, evaluar_formas, exog_intervenciones, filtrar, guardar_decisiones,
                           guardar_tabla, muestras, nombre_modelo, pronostico, requiere, residuos, simbolo, transformar)

estimacion = importlib.import_module('05_estimacion')
verificacion = importlib.import_module('06_verificacion')


#=== Funciones ===============================================
def errores_desde(res, y, fecha, H):
    """Errores de pronóstico a h = 1..H pasos desde el origen I - 1, con los parámetros del
    modelo sin intervención y la información hasta I - 1 (Guerrero, sección 7.2: forma del efecto)."""
    I = pd.Timestamp(fecha)
    y_previo = y.loc[:I - pd.DateOffset(months=1)]
    fc = pronostico(filtrar(y_previo, res.spec, res.params), y_previo, H)
    obs = y.reindex(fc.index)
    return pd.DataFrame({'h': fc['h'], 'observado': obs, 'pronostico': fc['pronostico_t'],
                         'error': obs - fc['pronostico_t'], 'ee': fc['ee_t']})


def comparar_formas(y, tareas):
    """tareas: {clave: (spec sin intervención, fechas)}. Estima todas las combinaciones de formas en
    paralelo y ordena por: todos los ω significativos, menos atípicos y menor BIC."""
    trabajos = [(k, spec, fechas, formas) for k, (spec, fechas) in tareas.items()
                for formas in itertools.product(cfg.FORMAS_INTERVENCION, repeat=len(fechas))]
    with ProcessPoolExecutor(max_workers=cfg.NUCLEOS) as ex:
        salida = list(ex.map(evaluar_formas, *zip(*[(y, s, f, fm) for _, s, f, fm in trabajos])))
    tablas = {}
    for k in tareas:
        t = pd.DataFrame([o for (kk, *_), o in zip(trabajos, salida) if kk == k])
        t['_orden'] = ~t['omegas_significativos']
        tablas[k] = t.sort_values(['_orden', 'n_atipicos', 'BIC']).drop(columns='_orden').reset_index(drop=True)
    return tablas


def pasa_filtro(resumen, detalle):
    """Filtro de la regla de selección: Ljung-Box en K = 12, 24 y 36 sin rechazo, parsimonia,
    admisibilidad y estabilidad. Normalidad y atípicos marginales no descalifican."""
    lb = all(detalle[f'LB{k}_p'] >= cfg.ALPHA for k in cfg.REZAGOS_LB)
    return lb and all(resumen[c].startswith('Sí') for c in cfg.SUPUESTOS_FILTRO if c != '4. Independencia')


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'constante', 'finalistas', 'atipicos_paso6', 'specs_sin_intervencion')
    _, z_train, _, _ = muestras()
    lam = dec['lambda_']
    y = transformar(z_train, lam)
    UNIDAD = 'puntos del índice' if lam == 1 else ('ℓₜ = 100 log Zₜ (≈ %)' if lam == 0 else 'escala transformada')
    SERIE = simbolo(lam)
    finalistas = list(dec['finalistas'])
    specs0 = dec['specs_sin_intervencion']
    base = {k: ajustar(y, specs0[k]) for k in finalistas}

    # Formas con la estructura de cada finalista. Fechas: sus atípicos con causa económica documentada;
    # se repite si al intervenir aparecen atípicos nuevos que también tengan causa documentada.
    fechas = {k: [f for f in dec['atipicos_paso6'][k] if f in cfg.EVENTOS] for k in finalistas}
    sin_causa = {k: [f for f in dec['atipicos_paso6'][k] if f not in cfg.EVENTOS] for k in finalistas}
    pendientes = {k: v for k, v in fechas.items() if v}
    tablas_formas, intervenciones = {}, {k: [] for k in finalistas}
    for ronda in range(3):
        if not pendientes:
            break
        nuevas = comparar_formas(y, {k: (specs0[k], fechas[k]) for k in pendientes})
        tablas_formas.update(nuevas)
        siguientes = {}
        for k, t in nuevas.items():
            intervenciones[k] = t.loc[0, 'spec']['intervenciones']
            atip = pruebas.atipicos(residuos(ajustar(y, t.loc[0, 'spec'])), cfg.UMBRAL_ATIPICO)
            extra = [f'{f:%Y-%m-%d}' for f in atip.index[atip['atipico']]
                     if f'{f:%Y-%m-%d}' in cfg.EVENTOS and f'{f:%Y-%m-%d}' not in fechas[k]]
            if extra:
                fechas[k] = sorted(fechas[k] + extra)
                siguientes[k] = fechas[k]
        pendientes = siguientes

    # Pruebas de Guerrero con cada finalista sin intervención: errores desde I - 1 y estadístico C
    errores, pruebas_C = {}, []
    for k in finalistas:
        for f in fechas[k]:
            errores[(k, f)] = errores_desde(base[k], y, f, cfg.H_INTERVENCION)
            a = residuos(base[k]).loc[f:].iloc[:cfg.H_INTERVENCION]
            C = pruebas.estadistico_C(a, base[k].params['sigma2'], cfg.ALPHA)
            pruebas_C.append({'modelo': k, 'fecha': f, 'evento': cfg.EVENTOS[f]['nombre'], **C,
                              'decision': pruebas.decision(C['rechaza'], cfg.ALPHA)})

    # Resto de los modelos (no finalistas y referencia determinista): intervenciones del primer finalista
    # en el orden del FIX (fechas y formas; los δ se reestiman), para reportar sus ocho supuestos
    todos = list(specs0)
    sin_delta = [{kk: vv for kk, vv in i.items() if kk not in ('delta', 'delta_estimada')}
                 for i in intervenciones[finalistas[0]]]
    interv_modelo = {k: intervenciones.get(k, sin_delta) for k in todos}
    resultados = estimacion.estimar_candidatos(y, dec['constante'], interv_modelo, claves=todos)

    # Deriva: en los finalistas con constante, ¿los residuos de 2021-2023 son sistemáticamente positivos?
    ini, fin = cfg.PERIODO_DERIVA
    filas = []
    for k in finalistas:
        if resultados[k].spec['constante']:
            a = residuos(resultados[k]).loc[ini:fin]
            t = pruebas.prueba_t_media(a, cfg.ALPHA)
            filas.append({'modelo': k, 'periodo': f'{ini[:7]} a {fin[:7]}', 'n': t['n'], 'media_residuos': t['media'],
                          't': t['t'], 'valor_p': t['valor_p'], 'positivos_%': 100 * (a > 0).mean(),
                          'evidencia': bool(t['rechaza'] and t['media'] > 0)})
    deriva = pd.DataFrame(filas, columns=['modelo', 'periodo', 'n', 'media_residuos', 't', 'valor_p', 'positivos_%',
                                          'evidencia'])
    # Solo con evidencia: cambio temporal de la deriva en el periodo, con su significancia y estadístico C
    for k in deriva.loc[deriva['evidencia'], 'modelo']:
        spec_d = dict(resultados[k].spec)
        spec_d['intervenciones'] = intervenciones[k] + [{'fecha': ini, 'forma': 'deriva', 'fin': fin}]
        clave = f'{k}+deriva'
        resultados[clave] = ajustar(y, spec_d)
        errores[(clave, ini)] = errores_desde(resultados[k], y, ini, cfg.H_INTERVENCION)
        a = residuos(resultados[k]).loc[ini:].iloc[:cfg.H_INTERVENCION]
        C = pruebas.estadistico_C(a, resultados[k].params['sigma2'], cfg.ALPHA)
        pruebas_C.append({'modelo': clave, 'fecha': ini, 'evento': 'Cambio de deriva', **C,
                          'decision': pruebas.decision(C['rechaza'], cfg.ALPHA)})
        finalistas.append(clave)

    # Los ocho supuestos con intervención para todos los modelos y filtro de la regla de selección
    _, orden, _, resumenes, detalles = verificacion.verificar_modelos(resultados, '07', ' con intervención')
    filtro = pd.DataFrame([{'modelo': k, 'finalista': k in finalistas,
                            'intervenciones': 'propias' if k in finalistas else f'de {finalistas[0]}',
                            'LB_12_24_36': all(detalles[k][f'LB{h}_p'] >= cfg.ALPHA for h in cfg.REZAGOS_LB),
                            **{c: resumenes[k][c].startswith('Sí') for c in cfg.SUPUESTOS_FILTRO[1:]},
                            'fallas': detalles[k]['fallas'], 'BIC': detalles[k]['BIC'],
                            'pasa_filtro': k in finalistas and pasa_filtro(resumenes[k], detalles[k])}
                           for k in resultados])
    modelos_filtro = filtro.loc[filtro['pasa_filtro'], 'modelo'].tolist()
    parametros, criterios_tabla, corr = estimacion.tablas_estimacion(resultados)
    cociente = {k: float(np.sqrt(resultados[k].params['sigma2'] / base[k].params['sigma2']))
                for k in finalistas if k in base}

    #=== Resultados ==========================================
    guardar_tabla(pd.DataFrame(pruebas_C), '07_estadistico_C', index=False)
    guardar_tabla(pd.concat({f'{k} | {f}': e for (k, f), e in errores.items()}, names=['modelo_intervencion', 'fecha']),
                  '07_errores_pronostico')
    guardar_tabla(pd.concat({k: t.drop(columns='spec') for k, t in tablas_formas.items()}, names=['modelo', 'fila']),
                  '07_comparacion_formas')
    guardar_tabla(parametros, '07_parametros', index=False)
    guardar_tabla(criterios_tabla, '07_criterios', index=False)
    guardar_tabla(corr, '07_correlaciones', index=False)
    guardar_tabla(deriva, '07_deriva', index=False)
    guardar_tabla(filtro, '07_filtro', index=False)
    guardar_tabla(pd.DataFrame([{'modelo': k, 'atipico_sin_causa': f} for k, v in sin_causa.items() for f in v]),
                  '07_atipicos_sin_causa', index=False)
    guardar_decisiones(specs_intervencion={k: r.spec for k, r in resultados.items()}, modelos_filtro=modelos_filtro,
                       finalistas_7=finalistas, cociente_sigma=cociente,
                       fallas_intervencion={k: int(d['fallas']) for k, d in detalles.items()})

    #=== Gráficas ============================================
    # Errores de pronóstico desde I-1 de cada finalista: la forma de los errores sugiere la de la intervención
    for k in finalistas:
        fk = [f for (kk, f) in errores if kk == k]
        if not fk:
            continue
        fig, axes = g.figura(f'Modelo {k}: errores de pronóstico desde el mes previo a cada intervención',
                             f"Observado menos pronóstico, {UNIDAD}; {nombre_modelo(base.get(k, resultados[k]).spec)} "
                             'con información hasta I − 1', 1, len(fk), figsize=(5.5 * len(fk), 4.6), squeeze=False)
        for ax, f in zip(axes[0], fk):
            e = errores[(k, f)]
            ax.fill_between(e['h'], -1.96 * e['ee'], 1.96 * e['ee'], color=g.TEAL, alpha=0.15, lw=0, label='±1.96 ee')
            ax.axhline(0, color=g.CHARCOAL, lw=0.8)
            fuera = e['error'].abs() > 1.96 * e['ee']
            ax.plot(e['h'], e['error'], color=g.NAVY, lw=1.2)
            ax.scatter(e['h'], e['error'], color=np.where(fuera, g.RED, g.NAVY), s=30, zorder=3)
            C = next(c for c in pruebas_C if c['modelo'] == k and c['fecha'] == f)
            nombre_ev = cfg.EVENTOS[f]['nombre'] if f in cfg.EVENTOS else 'Cambio de deriva'
            ax.set_title(f"{nombre_ev}: I = {g.fecha_es(pd.Timestamp(f))}")
            ax.text(0.02, 0.04, f"C = {C['C']:.2f} {'>' if C['rechaza'] else '≤'} χ²₍{C['H']}₎ = {C['critico']:.2f}",
                    transform=ax.transAxes, fontsize=8.5)
            ax.set_xlabel('Pasos después de I − 1 (h)')
            ax.set_ylabel(f"Error ({'puntos' if lam == 1 else UNIDAD})")
            ax.set_xticks(e['h'])
            ax.legend(loc='upper right')
        g.guardar(fig, f'07_errores_intervencion_{k}',
                  nota='Nota: en rojo los errores fuera de ±1.96 errores estándar. C = Σ eₜ(1)² / σ̂²ₐ con H = '
                       f'{cfg.H_INTERVENCION} meses (Guerrero, 7.2); H0: la intervención no tuvo efecto.')

    # Serie con las intervenciones y su efecto estimado, para cada modelo que pasa el filtro
    for k in modelos_filtro:
        res_k = resultados[k]
        if not res_k.spec['intervenciones']:
            continue
        x = exog_intervenciones(y.index, res_k.spec['intervenciones'])
        efectos = x * res_k.params[x.columns].values
        corregida = y - efectos.sum(axis=1)
        fig, (ax1, ax2) = g.figura(f'Modelo {k}: cambio mensual del INPC observado y corregido, y efecto de las '
                                   'intervenciones',
                                   f'{UNIDAD[0].upper() + UNIDAD[1:]}; {nombre_modelo(res_k.spec, corto=True)} con '
                                   'intervenciones, entrenamiento', 2, 1, figsize=(11, 7.4), sharex=True,
                                   gridspec_kw={'height_ratios': [1.6, 1]})
        ax1.plot(y.index, y.diff(), color=g.NAVY, lw=1.1, label=f'∇{SERIE} observado')
        ax1.plot(y.index, corregida.diff(), color=g.TEAL, lw=1.1,
                 label=f'∇{SERIE} corregido (sin el efecto de las intervenciones)')
        ax1.axhline(0, color=g.CHARCOAL, lw=0.7)
        ax1.set_ylabel('Cambio mensual (puntos)' if lam == 1 else 'Cambio mensual (≈ %)')
        ax1.legend(loc='lower left')
        for i, col, color in zip(res_k.spec['intervenciones'], efectos.columns, [g.GOLD, g.BLUE, g.TEAL, g.NAVY]):
            f = pd.Timestamp(i['fecha'])
            for ax in (ax1, ax2):
                ax.axvline(f, color=g.RED, lw=1, ls='--')
            w = res_k.params[col]
            forma = FORMAS_ES[i['forma']] + (f", δ = {i['delta']:.2f}" if 'delta' in i else '')
            efecto_pct = f" ({100 * np.expm1(w / cfg.ESCALA_LOG):+.2f}% en el INPC)" if lam == 0 else ''
            nombre_ev = cfg.EVENTOS.get(i['fecha'], {'nombre': 'Cambio de deriva'})['nombre']
            ax1.annotate(f"{nombre_ev}\n{g.fecha_es(f)}: {forma}\nω = {w:+.3f}{efecto_pct}",
                         xy=(f, 0.97), xycoords=('data', 'axes fraction'), xytext=(5, 0), textcoords='offset points',
                         va='top', fontsize=8, color=g.RED)
            ax2.step(efectos.index, efectos[col], where='post', lw=1.6, color=color,
                     label=f"{nombre_ev} ({FORMAS_ES[i['forma']]})")
        ax2.axhline(0, color=g.CHARCOAL, lw=0.7)
        ax2.set_ylabel('Efecto εₜ (puntos)' if lam == 1 else 'Efecto εₜ (100 log)')
        ax2.set_title('Efecto estimado de cada intervención sobre el nivel del INPC')
        ax2.set_xlabel('Mes')
        ax2.legend(loc='upper left')
        g.eje_fechas(ax2, 12)
        g.guardar(fig, f'07_efectos_intervencion_{k}',
                  nota='Nota: las líneas rojas marcan las fechas de intervención. El efecto se estima junto con el modelo '
                       'ARIMA por máxima verosimilitud (Guerrero, ec. 7.1.12).')

    # Residuos de los finalistas con constante en 2021-2023: ¿cambió la deriva?
    if len(deriva):
        fig, axes = g.figura('Residuos en 2021–2023: ¿la deriva cambió durante el choque inflacionario?',
                             f'Residuos âₜ ({UNIDAD}) de los finalistas con constante e intervenciones, entrenamiento',
                             len(deriva), 1, figsize=(11, 2.4 * len(deriva) + 1.6), sharex=True, squeeze=False)
        for ax, (_, r) in zip(axes[:, 0], deriva.iterrows()):
            a = residuos(resultados[r['modelo']])
            ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin) + pd.DateOffset(months=1), color=g.GRID_GRIS, alpha=0.8, lw=0)
            ax.bar(a.index, a, width=25, color=np.where(a > 0, g.NAVY, g.TEAL))
            ax.hlines(r['media_residuos'], pd.Timestamp(ini), pd.Timestamp(fin), color=g.GOLD, lw=2.2,
                      label=f"Media {ini[:4]}–{fin[:4]} = {r['media_residuos']:+.3f} (t = {r['t']:.2f}, p = {r['valor_p']:.3f})")
            ax.axhline(0, color=g.CHARCOAL, lw=0.7)
            ax.set_title(f"Modelo {r['modelo']}")
            ax.set_ylabel('Residuo')
            ax.legend(loc='upper left')
        axes[-1, 0].set_xlabel('Mes')
        g.eje_fechas(axes[-1, 0], 12)
        g.guardar(fig, '07_residuos_deriva',
                  nota='Nota: sombreado = periodo revisado. Prueba t de media cero de los residuos del periodo (H0: media 0); '
                       'solo con evidencia de residuos positivos se evalúa una intervención en la deriva.')

    print('Paso 7 listo.')
    for k, t in tablas_formas.items():
        print(f'Formas con el modelo {k}:\n' +
              t[['formas', 'omegas', 'deltas', 'omegas_significativos', 'n_atipicos', 'BIC']].head(5).to_string())
    print(pd.DataFrame(pruebas_C)[['modelo', 'fecha', 'C', 'valor_p']].to_string(index=False))
    print(deriva.round(3).to_string(index=False))
    print(filtro.to_string(index=False))
    print(f'Pasan el filtro: {modelos_filtro}')
