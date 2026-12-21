"""Paso 10. Modelo elegido reestimado con la muestra completa, verificación y pronóstico
del INPC y de la inflación interanual hasta FIN_PRONOSTICO."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import importlib

import numpy as np
import pandas as pd
from statsmodels.tsa.arima_process import arma2ma

import config as cfg
from utils import graficas as g
from utils.modelos import (ajustar, bootstrap, bootstrap_reestimacion, criterios, guardar_decisiones, guardar_tabla,
                           exog_spec, inflacion_bootstrap, inflacion_pronostico, intervalos, intervalos_bootstrap, muestras,
                           nombre_modelo, polinomios_totales, pronostico, requiere, residuos, tabla_parametros,
                           transformar, verificar)

verificacion = importlib.import_module('06_verificacion')

#=== Datos ===================================================
dec = requiere('lambda_', 'spec_final', 'modelo_final', 'usar_bootstrap')
lam = dec['lambda_']
z, _, _, df = muestras()
y = transformar(z, lam)
H = (pd.Timestamp(cfg.FIN_PRONOSTICO).year - z.index[-1].year) * 12 + pd.Timestamp(cfg.FIN_PRONOSTICO).month - z.index[-1].month

#=== Estimación y verificación con la muestra completa =======
res = ajustar(y, dec['spec_final'])
resumen, detalle, atip, _ = verificar(res)
verificacion.grafica_diagnostico(res, dec['modelo_final'], atip, '10_diagnostico_final', ', muestra completa')
parametros = tabla_parametros(res)

#=== Pronóstico a pasos ======================================
fc = pronostico(res, y, H)
inpc = intervalos(fc, lam)
pi = inflacion_pronostico(fc, inpc, df['inpc'], lam, res.params['sigma2'])

# Comprobación de la implementación: pesos psi contra statsmodels (arma2ma) y pronóstico puntual
# de la serie diferenciada contra el filtro de Kalman de statsmodels
ar, ma = polinomios_totales(res)
psi_sm = arma2ma(ar, ma, lags=H)
x_fut = exog_spec(pd.date_range(y.index[0], fc.index[-1], freq='MS'), res.spec)
x_fut = x_fut.iloc[-H:] if x_fut is not None else None
w_sm = res.get_forecast(H, exog=x_fut).predicted_mean.values
d, D = res.spec['orden'][1], res.spec['estacional'][1]
w_propio = pd.concat([y, fc['pronostico_t']])
for _ in range(D):
    w_propio = w_propio.diff(cfg.S)
for _ in range(d):
    w_propio = w_propio.diff()
comprobacion = pd.DataFrame({'h': fc['h'].values, 'psi_propio': fc['psi'].values, 'psi_statsmodels': psi_sm,
                             'w_propio': w_propio.values[-H:], 'w_statsmodels': w_sm})
comprobacion['dif_psi'] = comprobacion['psi_propio'] - comprobacion['psi_statsmodels']
comprobacion['dif_w'] = comprobacion['w_propio'] - comprobacion['w_statsmodels']

# Bootstrap: se usa en los abanicos solo si el Paso 8 lo pidió; con BOOTSTRAP_ROBUSTEZ se
# calcula de todos modos para compararlo con los intervalos normales
boot = boot_pi = comparacion_boot = None
if dec['usar_bootstrap'] or cfg.BOOTSTRAP_ROBUSTEZ:
    sim_b = bootstrap(res, y, H, cfg.R_BOOTSTRAP, cfg.SEMILLA)
    boot, sim = intervalos_bootstrap(sim_b, lam, fc.index)
    boot_pi = inflacion_bootstrap(sim, df['inpc'], fc.index)
    sim_r = bootstrap_reestimacion(res, y, H, cfg.B_REESTIMACION, cfg.R_POR_REESTIMACION, cfg.SEMILLA)
    boot_r, sim_rn = intervalos_bootstrap(sim_r, lam, fc.index)
    boot_r_pi = inflacion_bootstrap(sim_rn, df['inpc'], fc.index)
    guardar_tabla(boot.join(boot_r, rsuffix='_reest'), '10_bootstrap_inpc')
    guardar_tabla(boot_pi.join(boot_r_pi, rsuffix='_reest'), '10_bootstrap_inflacion')
    comparacion_boot = pd.DataFrame({
        'h': fc['h'].values,
        'normal_pronostico': pi['pronostico'].values, 'normal_li_95': pi['li_95'].values, 'normal_ls_95': pi['ls_95'].values,
        'boot_mediana': boot_pi['mediana'].values, 'boot_li_95': boot_pi['li_95'].values, 'boot_ls_95': boot_pi['ls_95'].values,
        'reest_mediana': boot_r_pi['mediana'].values, 'reest_li_95': boot_r_pi['li_95'].values,
        'reest_ls_95': boot_r_pi['ls_95'].values}, index=fc.index.strftime('%Y-%m'))
    for m in ('normal', 'boot', 'reest'):
        comparacion_boot[f'{m}_ancho_95'] = comparacion_boot[f'{m}_ls_95'] - comparacion_boot[f'{m}_li_95']
    guardar_tabla(comparacion_boot, '10_bootstrap_comparacion')

#=== Resultados ==============================================
usa_boot = bool(dec['usar_bootstrap'])
banda_inpc, banda_pi = (boot, boot_pi) if usa_boot else (inpc, pi)
cols = ['pronostico'] + [f'{l}_{int(n*100)}' for n in (0.80, 0.95) for l in ('li', 'ls')]
final = pd.concat([inpc[['h', 'ee_t'] + cols].add_prefix('inpc_').rename(columns={'inpc_h': 'h', 'inpc_ee_t': 'ee'}),
                   pi[cols + ['denominador']].add_prefix('inflacion_')], axis=1)
if boot is not None:
    bandas = [f'{l}_{int(n*100)}' for n in (0.80, 0.95) for l in ('li', 'ls')]
    final = pd.concat([final, boot[bandas].add_prefix('inpc_boot_'), boot_pi[bandas].add_prefix('inflacion_boot_')], axis=1)
final.index = final.index.strftime('%Y-%m')
guardar_tabla(final, '10_pronostico_final')
guardar_tabla(inpc.join(pi, rsuffix='_pi'), '10_pronostico_completo')
guardar_tabla(parametros, '10_parametros_muestra_completa', index=False)
guardar_tabla(pd.Series(resumen, name=f"{dec['modelo_final']}: {nombre_modelo(res.spec)}").to_frame(), '10_supuestos')
guardar_tabla(atip[atip['atipico']], '10_atipicos')
guardar_tabla(comprobacion, '10_comprobacion_psi', index=False)
dic = [f for f in pi.index if f.month == 12]
guardar_decisiones(pronostico_final={f'{f:%Y-%m}': {'inflacion': pi.loc[f, 'pronostico'], 'li_95': pi.loc[f, 'li_95'],
                                                    'ls_95': pi.loc[f, 'ls_95'], 'inpc': inpc.loc[f, 'pronostico'],
                                                    'li_95_oficial': banda_pi.loc[f, 'li_95'],
                                                    'ls_95_oficial': banda_pi.loc[f, 'ls_95']}
                                     for f in dic},
                   fallas_muestra_completa=detalle['fallas'], criterios_completa=criterios(res))

#=== Gráficas ================================================
inicio = fc.index[0]
hist = z.iloc[-cfg.MESES_HISTORIA:]
pi_hist = df['inflacion'].reindex(hist.index)
nombre = nombre_modelo(res.spec, corto=True) + ' con intervención'
metodo = 'bootstrap de residuos' if usa_boot else 'normales (pesos ψ)'


def abanico_final(ax, obs, bandas, punto, normal, ylabel):
    g.abanico(ax, bandas.index, bandas, cfg.NIVELES)
    if usa_boot:
        ax.plot(normal.index, normal['li_95'], color=g.CHARCOAL, ls='--', lw=1, label='Intervalo normal al 95%')
        ax.plot(normal.index, normal['ls_95'], color=g.CHARCOAL, ls='--', lw=1)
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
abanico_final(ax, hist, banda_inpc, inpc['pronostico'], inpc, 'Índice (2Q jul 2018 = 100)')
ult = pd.concat([inpc['pronostico'], banda_inpc[['li_95', 'ls_95']]], axis=1).iloc[-1]
ax.annotate(f"{g.fecha_es(inpc.index[-1])}: {ult['pronostico']:.2f}\n95%: [{ult['li_95']:.2f}, {ult['ls_95']:.2f}]",
            xy=(inpc.index[-1], ult['pronostico']), xytext=(-110, 45), textcoords='offset points', fontsize=8.5,
            arrowprops=dict(arrowstyle='-', color=g.CHARCOAL, lw=0.7))
ax.legend(loc='upper left', ncol=2)
g.guardar(fig, '10_abanico_inpc',
          nota=f'Nota: últimos {cfg.MESES_HISTORIA} meses observados; los intervalos se ensanchan con el horizonte '
               f"porque el INPC es un proceso integrado (d = {res.spec['orden'][1]}, D = {res.spec['estacional'][1]}).")

fig, ax = g.figura('Pronóstico de la inflación interanual: gráfica de abanico',
                   f'Variación anual del INPC en %; {nombre}; intervalos {metodo} al 50, 80 y 95%', figsize=(11, 5.6))
ax.axhspan(*cfg.BANDA_META, color=g.GRID_GRIS, alpha=0.55, lw=0, zorder=0)
ax.axhline(cfg.META, color=g.CHARCOAL, lw=1, ls=':', zorder=1)
ax.annotate('Meta de Banxico: 3% ± 1 pp', xy=(hist.index[1], cfg.BANDA_META[0] + 0.08), fontsize=8.5, color=g.CHARCOAL)
abanico_final(ax, pi_hist, banda_pi, pi['pronostico'], pi, 'Inflación anual (%)')
for f in dic:
    ax.annotate(f"{g.fecha_es(f)}: {pi.loc[f, 'pronostico']:.2f}%\n95%: [{banda_pi.loc[f, 'li_95']:.2f}, "
                f"{banda_pi.loc[f, 'ls_95']:.2f}]",
                xy=(f, pi.loc[f, 'pronostico']), xytext=(-90, -95) if f == dic[0] else (-70, 75), textcoords='offset points',
                fontsize=8.5, ha='center', arrowprops=dict(arrowstyle='-', color=g.CHARCOAL, lw=0.7),
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
ax.legend(loc='upper left', ncol=2)
salto = pi.index[pi['denominador'] == 'pronosticado']
g.guardar(fig, '10_abanico_inflacion',
          nota='Nota: hasta h = 12 el denominador INPC(t−12) es observado; '
               + (f'en {", ".join(g.fecha_es(f) for f in salto)} también es pronóstico ('
                  + ('intervalo exacto en log con la covarianza de e(h) y e(h−12)).' if lam == 0
                     else 'método delta con la covarianza de los errores).') if len(salto) else ''))

print(f'Paso 10 listo: {nombre_modelo(res.spec)} con n = {res.nobs}; fallan {detalle["fallas"]} supuestos.')
print(final[['inpc_pronostico', 'inpc_li_95', 'inpc_ls_95', 'inflacion_pronostico', 'inflacion_li_95',
             'inflacion_ls_95']].round(3).to_string())
print(f"Comprobación: máx |Δψ| = {comprobacion['dif_psi'].abs().max():.2e}, máx |Δw| = {comprobacion['dif_w'].abs().max():.2e}")

# Comparación de intervalos al 95%: normales (pesos ψ) contra bootstrap simple y con reestimación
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
                   f"{ult['boot_ancho_95']:.2f} pp, con reestimación {ult['reest_ancho_95']:.2f} pp. Los abanicos usan "
                   f"{'el bootstrap' if usa_boot else 'los intervalos normales'} (decisión del Paso 8).")
    print(comparacion_boot[['normal_li_95', 'normal_ls_95', 'boot_li_95', 'boot_ls_95', 'reest_li_95',
                            'reest_ls_95']].round(2).to_string())
