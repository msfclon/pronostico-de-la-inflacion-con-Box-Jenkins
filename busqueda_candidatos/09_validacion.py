"""Paso 9. Validación en los últimos 12 meses y selección del modelo. Para cada modelo que pasa el
filtro del Paso 7 (más la referencia determinista y el modelo A de la versión anterior): origen fijo
y origen móvil (reestimando en cada origen), errores por horizonte, cobertura, U de Theil contra el
paseo aleatorio de la inflación interanual y errores en abr-may y jun-sep de 2026. Gana el modelo
del filtro con menor RMSE medio de la inflación con origen móvil en h = 1, 3, 6 y 12."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as cfg
from utils import graficas as g
from utils.modelos import (ajustar, bootstrap, bootstrap_reestimacion, criterios, etiqueta, guardar_decisiones,
                           guardar_tabla, inflacion_bootstrap, inflacion_pronostico, intervalos, intervalos_bootstrap,
                           k_arma, muestras, nombre_modelo, pronosticar_desde, pronostico, requiere, transformar)


#=== Funciones ===============================================
def errores(obs, pron):
    e = obs - pron
    return {'RMSE': np.sqrt(np.mean(e ** 2)), 'MAE': np.mean(np.abs(e)), 'MAPE': 100 * np.mean(np.abs(e / obs)),
            'sesgo': np.mean(e)}


def cobertura(obs, li, ls):
    return 100 * np.mean((obs >= li) & (obs <= ls))


def misma_spec(a, b):
    """Mismos órdenes, constante, indicadoras e intervenciones (fecha y forma)."""
    clave = lambda s: (tuple(s['orden']), tuple(s['estacional']), bool(s['constante']), bool(s.get('mensuales')),
                       tuple((i['fecha'], i['forma']) for i in s['intervenciones']))
    return clave(a) == clave(b)


def nombre_corto(k):
    return 'Ref. determinista' if k == cfg.CLAVE_REFERENCIA else k


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'specs_intervencion', 'modelos_filtro', 'normalidad')
    lam = dec['lambda_']
    z, z_train, z_valid, df = muestras()
    z_hist = df['inpc']                           # incluye 2014 para los denominadores de la inflación
    pi_obs = df['inflacion']
    H = len(z_valid)
    y_train = transformar(z_train, lam)

    # Modelos a validar: los del filtro, la referencia determinista y el A de la versión anterior
    filtro = dec['modelos_filtro']
    modelos = {k: dec['specs_intervencion'][k] for k in filtro}
    if cfg.CLAVE_REFERENCIA in dec['specs_intervencion']:
        modelos[cfg.CLAVE_REFERENCIA] = dec['specs_intervencion'][cfg.CLAVE_REFERENCIA]
    alias_v2 = None
    if cfg.DECISIONES_V2.exists():
        spec_v2 = json.loads(cfg.DECISIONES_V2.read_text(encoding='utf-8'))['spec_final']
        alias_v2 = next((k for k, s in modelos.items() if misma_spec(s, spec_v2)), None)
        if alias_v2 is None:
            modelos['A (v2)'] = spec_v2

    # Origen móvil: en cada mes se agrega el dato, se reestima y se pronostica lo que resta. El primer
    # origen (fin del entrenamiento) es el origen fijo. Modelos y orígenes en paralelo.
    origenes = [z_train.index[-1] + pd.DateOffset(months=o) for o in range(H)]
    trabajos = [(k, o) for k in modelos for o in origenes]
    with ProcessPoolExecutor(max_workers=cfg.NUCLEOS) as ex:
        salida = list(ex.map(pronosticar_desde, [z.loc[:o] for _, o in trabajos], [modelos[k] for k, _ in trabajos],
                             [lam] * len(trabajos), [H - i % H for i in range(len(trabajos))], [z_hist] * len(trabajos)))
    bloques = []
    for (k, o), (inpc, pi) in zip(trabajos, salida):
        b = inpc.join(pi, rsuffix='_pi').reset_index()
        b.insert(0, 'origen', o)
        b.insert(0, 'modelo', k)
        bloques.append(b)
    movil = pd.concat(bloques, ignore_index=True)
    movil['observado'] = movil['fecha'].map(z_valid)
    movil['inflacion_obs'] = movil['fecha'].map(pi_obs)
    movil['paseo_aleatorio'] = movil['origen'].map(pi_obs)     # pi_hat(T+h) = pi(T)
    movil['error_inpc'] = movil['observado'] - movil['pronostico']
    movil['error_pi'] = movil['inflacion_obs'] - movil['pronostico_pi']
    movil['error_pa'] = movil['inflacion_obs'] - movil['paseo_aleatorio']
    movil['dentro_95_pi'] = (movil['inflacion_obs'] >= movil['li_95_pi']) & (movil['inflacion_obs'] <= movil['ls_95_pi'])
    fijo = movil[movil['origen'] == origenes[0]]
    un_paso = movil[movil['h'] == 1]

    # Errores por horizonte con origen móvil y U de Theil = RMSE del modelo / RMSE del paseo aleatorio
    rmse = lambda e: np.sqrt((e ** 2).mean())
    por_h = movil.groupby(['modelo', 'h']).agg(
        n=('error_pi', 'size'), RMSE_pi=('error_pi', rmse), MAE_pi=('error_pi', lambda e: e.abs().mean()),
        sesgo_pi=('error_pi', 'mean'), cobertura_95_pi=('dentro_95_pi', lambda d: 100 * d.mean()),
        RMSE_paseo=('error_pa', rmse), MAE_paseo=('error_pa', lambda e: e.abs().mean()),
        RMSE_inpc=('error_inpc', rmse)).reset_index()
    por_h['U_Theil'] = por_h['RMSE_pi'] / por_h['RMSE_paseo']
    por_h = por_h.merge(fijo[['modelo', 'h', 'error_pi', 'error_inpc']].rename(
        columns={'error_pi': 'error_fijo_pi', 'error_inpc': 'error_fijo_inpc'}), on=['modelo', 'h'])

    # Resumen: origen fijo (h = 1 a 12) y origen móvil a un paso, en INPC e inflación
    filas = []
    for k in modelos:
        for nombre, t in [('Origen fijo (h = 1 a 12)', fijo[fijo['modelo'] == k]),
                          ('Origen móvil (h = 1)', un_paso[un_paso['modelo'] == k])]:
            pa = errores(t['inflacion_obs'], t['paseo_aleatorio'])
            m_pi = errores(t['inflacion_obs'], t['pronostico_pi'])
            filas.append({'modelo': k, 'validacion': nombre, 'escala': 'INPC (puntos)',
                          **errores(t['observado'], t['pronostico']),
                          'cobertura_95': cobertura(t['observado'], t['li_95'], t['ls_95'])})
            filas.append({'modelo': k, 'validacion': nombre, 'escala': 'Inflación (pp)', **m_pi,
                          'cobertura_95': cobertura(t['inflacion_obs'], t['li_95_pi'], t['ls_95_pi']),
                          'U_Theil': m_pi['RMSE'] / pa['RMSE']})
            if k == list(modelos)[0]:
                filas.append({'modelo': 'Paseo aleatorio', 'validacion': nombre, 'escala': 'Inflación (pp)', **pa})
    tabla_errores = pd.DataFrame(filas)

    # Errores en las ventanas donde falló la versión anterior: abr-may y jun-sep de 2026
    filas = []
    for k in list(modelos) + ['Paseo aleatorio']:
        for ventana, (ini, fin) in cfg.VENTANAS_ERROR.items():
            for nombre, t in [('Origen fijo', fijo), ('Origen móvil (h = 1)', un_paso)]:
                t = t[(t['modelo'] == (k if k in modelos else list(modelos)[0])) & t['fecha'].between(ini, fin)]
                e = t['error_pa'] if k == 'Paseo aleatorio' else t['error_pi']
                filas.append({'modelo': k, 'ventana': ventana, 'validacion': nombre, 'n': len(e),
                              'RMSE_pi': rmse(e), 'error_medio_pi': e.mean()})
    ventanas = pd.DataFrame(filas)

    # Regla de selección entre los modelos del filtro: menor RMSE medio de la inflación con origen móvil
    # en h = 1, 3, 6 y 12; si la diferencia con el mejor es menor a TOLERANCIA_RMSE, menos parámetros
    # ARMA y luego menor BIC
    sel = por_h[por_h['h'].isin(cfg.HORIZONTES_SELECCION)].pivot(index='modelo', columns='h', values='RMSE_pi')
    sel.columns = [f'RMSE_h{h}' for h in sel.columns]
    sel['RMSE_medio'] = sel.mean(axis=1)
    sel['U_medio'] = por_h[por_h['h'].isin(cfg.HORIZONTES_SELECCION)].groupby('modelo')['U_Theil'].mean()
    sel['en_filtro'] = sel.index.isin(filtro)
    sel['k_arma'] = [k_arma(modelos[k]) for k in sel.index]
    sel['BIC'] = [criterios(ajustar(y_train, modelos[k]))['BIC'] for k in sel.index]
    mejor = sel.loc[sel['en_filtro'], 'RMSE_medio'].min()
    sel['dif_vs_mejor_%'] = 100 * (sel['RMSE_medio'] / mejor - 1)
    sel['empata'] = sel['en_filtro'] & (sel['RMSE_medio'] <= mejor * (1 + cfg.TOLERANCIA_RMSE))
    elegido = sel[sel['empata']].sort_values(['k_arma', 'BIC']).index[0]
    sel['elegido'] = sel.index == elegido
    sel = sel.sort_values(['en_filtro', 'RMSE_medio'], ascending=[False, True])
    spec_final = modelos[elegido]

    # Bootstrap de robustez con el modelo elegido (origen fijo): ancho y cobertura de los intervalos
    comparacion = None
    usar_boot = bool(dec['normalidad'][elegido]['usar_bootstrap'])
    if usar_boot or cfg.BOOTSTRAP_ROBUSTEZ:
        res = ajustar(y_train, spec_final)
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
    guardar_tabla(fijo, '09_origen_fijo', index=False)
    guardar_tabla(tabla_errores, '09_errores', index=False)
    guardar_tabla(por_h, '09_errores_por_horizonte', index=False)
    guardar_tabla(ventanas, '09_errores_ventanas', index=False)
    guardar_tabla(sel, '09_seleccion')
    guardar_decisiones(spec_final=spec_final, modelo_final=elegido, usar_bootstrap=usar_boot,
                       alias_v2=alias_v2, modelos_validados=list(modelos),
                       validacion={f"{r['modelo']} | {r['validacion']} | {r['escala']}":
                                   {c: r.get(c) for c in ('RMSE', 'MAE', 'cobertura_95', 'U_Theil')}
                                   for _, r in tabla_errores.iterrows()})

    #=== Gráficas ============================================
    # Comparación de modelos: RMSE por horizonte (origen móvil) y trayectorias con origen fijo
    colores = dict(zip(filtro, [g.NAVY, g.GOLD, g.TEAL, g.BLUE] * 3))
    estilos = {k: '-' if k in filtro else ':' for k in modelos}
    colores.update({k: g.CHARCOAL for k in modelos if k not in filtro})
    fig, (ax1, ax2) = g.figura('Validación de los modelos: error por horizonte y pronóstico con origen fijo',
                               'Inflación interanual en pp; dic-25 a nov-26; los modelos del filtro en línea continua',
                               1, 2, figsize=(12, 5.4))
    for k in modelos:
        t = por_h[por_h['modelo'] == k]
        ax1.plot(t['h'], t['RMSE_pi'], color=colores[k], ls=estilos[k], lw=2.4 if k == elegido else 1.4,
                 marker='o', ms=3.5, label=f"{nombre_corto(k)}{' (elegido)' if k == elegido else ''}")
        f = fijo[fijo['modelo'] == k]
        ax2.plot(f['fecha'], f['pronostico_pi'], color=colores[k], ls=estilos[k], lw=2.4 if k == elegido else 1.4)
    pa = por_h[por_h['modelo'] == list(modelos)[0]]
    ax1.plot(pa['h'], pa['RMSE_paseo'], color=g.RED, ls='--', lw=1.4, label='Paseo aleatorio')
    for h in cfg.HORIZONTES_SELECCION:
        ax1.axvline(h, color=g.GRID_GRIS, lw=6, zorder=0)
    ax1.set_xticks(range(1, H + 1))
    ax1.set_xlabel('Horizonte h (meses); en gris los usados en la selección')
    ax1.set_ylabel('RMSE (pp), origen móvil')
    ax1.set_title('RMSE de la inflación por horizonte')
    ax1.legend(loc='lower center', bbox_to_anchor=(0.47, 0.0), fontsize=8)
    for ini, fin in cfg.VENTANAS_ERROR.values():
        ax2.axvspan(pd.Timestamp(ini) - pd.DateOffset(days=15), pd.Timestamp(fin) + pd.DateOffset(days=15),
                    color=g.GRID_GRIS, alpha=0.8, lw=0)
    obs = pi_obs.loc[z_valid.index[0] - pd.DateOffset(months=6):z_valid.index[-1]]
    ax2.plot(obs.index, obs, color=g.NAVY, lw=0, marker='o', ms=5, label='Observada')
    ax2.plot([], [], color=g.CHARCOAL, lw=1.4, label='Pronóstico de cada modelo (colores a la izquierda)')
    ax2.axhline(pi_obs[origenes[0]], color=g.RED, ls='--', lw=1.2, label='Paseo aleatorio')
    ax2.set_ylabel('Inflación anual (%)')
    ax2.set_title('Pronóstico desde nov-25 (origen fijo)')
    ax2.legend(loc='upper left', fontsize=8)
    g.eje_fechas(ax2, 2)
    g.guardar(fig, '09_comparacion_modelos',
              nota='Nota: en gris, a la derecha, abr–may y jun–sep de 2026. Línea punteada gris oscuro = modelos de '
                   'referencia (no elegibles). Con origen móvil, h = 12 tiene un solo origen y h = 6 tiene siete.')

    # Gráficas del modelo elegido
    nombre = f'Modelo {elegido}: ' + nombre_modelo(spec_final, corto=True) + ' con intervención'
    fe = fijo[fijo['modelo'] == elegido].set_index('fecha')
    ue = un_paso[un_paso['modelo'] == elegido].set_index('fecha')
    he = por_h[por_h['modelo'] == elegido].set_index('h')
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
    n1 = panel_abanico(ax1, fe, hist, 'observado', 'pronostico', '', 'Índice (2Q jul 2018 = 100)', 'INPC')
    n2 = panel_abanico(ax2, fe, pi_hist, 'inflacion_obs', 'pronostico_pi', '_pi', 'Inflación anual (%)',
                       'Inflación interanual')
    ax2.axhline(cfg.META, color=g.CHARCOAL, lw=0.8, ls=':')
    ax1.legend(loc='upper left', ncol=2)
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
        ax.errorbar(ue.index, ue[pron], yerr=[ue[pron] - ue[f'li_95{pre}'], ue[f'ls_95{pre}'] - ue[pron]], fmt='o',
                    color=g.GOLD, ecolor=g.TEAL, elinewidth=6, alpha=0.9, capsize=0, ms=5,
                    label='Pronóstico a un mes e intervalo al 95%')
        fuera = (ue[obs_c] < ue[f'li_95{pre}']) | (ue[obs_c] > ue[f'ls_95{pre}'])
        ax.plot(ue.index, ue[obs_c], color=g.NAVY, lw=1.4, label='Observado')
        ax.scatter(ue.index, ue[obs_c], color=np.where(fuera, g.RED, g.NAVY), s=24, zorder=4)
        ax.set_ylabel(ylabel)
        ax.set_title(titulo)
    ax1.legend(loc='upper left')
    ax2.set_xlabel('Mes pronosticado')
    g.eje_fechas(ax2, 1)
    r = tabla_errores.set_index(['modelo', 'validacion', 'escala'])
    g.guardar(fig, '09_origen_movil',
              nota=f"Nota: RMSE a un mes = {r.loc[(elegido, 'Origen móvil (h = 1)', 'INPC (puntos)'), 'RMSE']:.3f} puntos "
                   f"del INPC y {r.loc[(elegido, 'Origen móvil (h = 1)', 'Inflación (pp)'), 'RMSE']:.3f} pp de inflación; "
                   'en rojo los datos fuera del intervalo al 95%.')

    fig, ax = g.figura('Errores de pronóstico de la inflación interanual por horizonte',
                       f'Puntos porcentuales (observado menos pronóstico); {nombre}', figsize=(10.5, 5))
    h = he.index.values
    ax.bar(h - 0.2, he['error_fijo_pi'], width=0.4, color=g.NAVY, label='Error con origen fijo (un origen)')
    ax.bar(h + 0.2, he['sesgo_pi'], width=0.4, color=g.GOLD, label='Error medio con origen móvil')
    ax.plot(h, he['MAE_pi'], color=g.TEAL, marker='o', lw=1.6, label='Error absoluto medio con origen móvil')
    ax.plot(h, he['MAE_paseo'], color=g.CHARCOAL, marker='s', ms=4, lw=1.2, ls='--',
            label='Error absoluto medio del paseo aleatorio (origen móvil)')
    ax.axhline(0, color=g.CHARCOAL, lw=0.8)
    ax.set_xticks(h, [f'{hh}\n(n={nn})' for hh, nn in zip(h, he['n'])])
    ax.set_xlabel('Horizonte h (meses)')
    ax.set_ylabel('Error (pp)')
    ax.legend(loc='lower left')
    g.guardar(fig, '09_errores_horizonte',
              nota='Nota: n = número de orígenes móviles con pronóstico a ese horizonte dentro de la validación. '
                   'Error positivo = el modelo subestimó la inflación. Paseo aleatorio: π(T+h) = π(T).')

    print('Paso 9 listo. Selección:\n' + sel.round(3).to_string())
    print(tabla_errores[tabla_errores['escala'] != 'INPC (puntos)'].round(3).to_string(index=False))
    print(ventanas.round(3).to_string(index=False))
    print(f'Elegido: {elegido} ({nombre_modelo(spec_final)}); A de la versión anterior = {alias_v2 or "validado aparte"}.')
    if comparacion is not None:
        print(comparacion.round(3).to_string(index=False))
