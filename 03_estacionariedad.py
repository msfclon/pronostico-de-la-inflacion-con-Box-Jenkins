"""Paso 3. Estacionariedad (ADF y KPSS), tipo de estacionalidad (raíces unitarias estacionales
con HEGY y OCSB; determinista contra estocástica estacionaria), orden de diferenciación d y D,
constante (t corregida por autocorrelación) y prueba F de igualdad de medias por mes."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import (ajustar, especificacion, guardar_decisiones, guardar_tabla, muestras, requiere, simbolo,
                           tabla_parametros, transformar)

#=== Datos ===================================================
dec = requiere('lambda_')
lam = dec['lambda_']
_, z_train, _, _ = muestras()
y = transformar(z_train, lam)
unidad = 'puntos del índice' if lam == 1 else ('100 log (≈ %)' if lam == 0 else 'escala transformada')


def diferenciar(x, d, D):
    for _ in range(D):
        x = x.diff(cfg.S)
    for _ in range(d):
        x = x.diff()
    return x.dropna()


ETIQUETAS = {(0, 0): 'T(Zₜ)', (1, 0): '∇T(Zₜ)', (0, 1): '∇₁₂T(Zₜ)', (1, 1): '∇∇₁₂T(Zₜ)',
             (2, 0): '∇²T(Zₜ)', (2, 1): '∇²∇₁₂T(Zₜ)'}
ETIQUETAS = {k: v.replace('T(Zₜ)', simbolo(lam)) for k, v in ETIQUETAS.items()}

#=== Análisis ================================================
# Términos deterministas: la serie en nivel tiene tendencia visible -> ADF y KPSS con constante y
# tendencia. En las diferencias se incluye constante solo si su media es significativamente
# distinta de cero (prueba t al 5%); una constante innecesaria resta potencia al ADF.
filas = []
for (d, D), etiqueta in ETIQUETAS.items():
    w = diferenciar(y, d, D)
    media = pruebas.prueba_t_media(w, cfg.ALPHA)
    det = 'ct' if d + D == 0 else ('c' if media['rechaza'] else 'n')
    fila = {'d': d, 'D': D, 'serie': etiqueta, 'n': len(w), 'media': media['media'], 'media_p': media['valor_p'],
            'desv_est': w.std(ddof=1), 'r1': w.autocorr(1), 'r12': w.autocorr(12),
            'r24': w.autocorr(24), 'r36': w.autocorr(36)}
    if (d, D) in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        a = pruebas.adf(w, det)
        k = pruebas.prueba_kpss(w, 'ct' if det == 'ct' else 'c')
        fila.update({'deterministas_ADF': det, 'ADF_tau': a['tau'], 'ADF_critico_1%': a['critico'],
                     'ADF_p': a['valor_p'], 'ADF_rezagos': a['rezagos'], 'ADF_rechaza': a['rechaza'],
                     'deterministas_KPSS': 'ct' if det == 'ct' else 'c', 'KPSS_eta': k['eta'],
                     'KPSS_critico_1%': k['critico'], 'KPSS_rezagos': k['rezagos'], 'KPSS_rechaza': k['rechaza']})
        fila['conclusion'] = ('Estacionaria' if a['rechaza'] and not k['rechaza'] else
                              'No estacionaria' if not a['rechaza'] and k['rechaza'] else 'Inconclusa')
    filas.append(fila)
tabla = pd.DataFrame(filas)

#=== Raíces unitarias estacionales (Guerrero 5.4.2) =========
# HEGY (Franses) sobre ℓ_t con indicadoras mensuales y tendencia, y OCSB con indicadoras. Los rezagos
# de la dependiente son los mínimos que dejan residuos de ruido blanco; los valores críticos salen de
# R_MC_ESTACIONAL series simuladas bajo H0 con el mismo n, deterministas y rezagos.
meses = y.index.month.values
a_e = cfg.ALPHA_ESTACIONARIEDAD
k_hegy, rez_hegy = pruebas.elegir_rezagos(pruebas.hegy_estadisticos, y.values, meses, cfg.REZAGOS_MAX_ESTACIONAL,
                                          tendencia=cfg.HEGY_TENDENCIA)
k_ocsb, rez_ocsb = pruebas.elegir_rezagos(pruebas.ocsb_estadisticos, y.values, meses, cfg.REZAGOS_MAX_ESTACIONAL)
hegy, _, n_hegy = pruebas.hegy_estadisticos(y.values, meses, k_hegy, cfg.HEGY_TENDENCIA)
ocsb, _, n_ocsb = pruebas.ocsb_estadisticos(y.values, meses, k_ocsb)
mc_hegy = pruebas.montecarlo_estacional(pruebas.hegy_estadisticos, pruebas.h0_hegy, len(y), meses, cfg.R_MC_ESTACIONAL,
                                        cfg.SEMILLA, rezagos=k_hegy, tendencia=cfg.HEGY_TENDENCIA)
mc_ocsb = pruebas.montecarlo_estacional(pruebas.ocsb_estadisticos, pruebas.h0_ocsb, len(y), meses, cfg.R_MC_ESTACIONAL,
                                        cfg.SEMILLA + 1, rezagos=k_ocsb)

HIPOTESIS = {'t_Π1': 'Raíz 1 (frecuencia cero)', 't_Π2': 'Raíz −1 (6 ciclos al año)',
             'F_Π3Π4': 'Raíces ±i (3 ciclos)', 'F_Π5Π6': 'Raíces −(√3 ± i)/2 (5 ciclos)',
             'F_Π7Π8': 'Raíces (√3 ± i)/2 (1 ciclo)', 'F_Π9Π10': 'Raíces −(1 ± i√3)/2 (4 ciclos)',
             'F_Π11Π12': 'Raíces (1 ± i√3)/2 (2 ciclos)', 'F_Π3..Π12': 'Todas las raíces complejas',
             'F_Π2..Π12': 'Todas las raíces estacionales',
             't_β1': 'β1 = 0: hace falta ∇', 't_β2': 'β2 = 0: hace falta ∇12', 'F_β1β2': 'β1 = β2 = 0: hace falta ∇∇12'}


def tabla_mc(observados, mc, prueba, n_reg, rezagos):
    """Estadístico observado contra su distribución Monte Carlo: t con cola izquierda, F con cola derecha."""
    filas = []
    for c, obs in observados.items():
        if c not in HIPOTESIS:
            continue
        izq = c.startswith('t_')
        sim = mc[c].values
        filas.append({'prueba': prueba, 'estadistico': c, 'H0': HIPOTESIS[c], 'observado': obs,
                      'critico_1%': np.quantile(sim, a_e if izq else 1 - a_e),
                      'critico_5%': np.quantile(sim, 0.05 if izq else 0.95),
                      'valor_p_MC': np.mean(sim <= obs) if izq else np.mean(sim >= obs),
                      'n_regresion': n_reg, 'rezagos': rezagos})
    t = pd.DataFrame(filas)
    t['rechaza'] = t['valor_p_MC'] < a_e
    t['decision'] = t['rechaza'].map(lambda r: pruebas.decision(r, a_e))
    return t


tabla_hegy = tabla_mc(hegy, mc_hegy, 'HEGY (Franses)', n_hegy, k_hegy)
tabla_ocsb = tabla_mc(ocsb, mc_ocsb, 'OCSB', n_ocsb, k_ocsb)
rech = pd.concat([tabla_hegy, tabla_ocsb]).set_index('estadistico')['rechaza']
pares_no_rechazados = [c for c in ('F_Π3Π4', 'F_Π5Π6', 'F_Π7Π8', 'F_Π9Π10', 'F_Π11Π12') if not rech[c]]
# D = 0 solo si HEGY rechaza la raíz semestral (Π2) y la prueba conjunta de las complejas (Π3..Π12)
# y OCSB rechaza β2 = 0; la tabla de Guerrero para OCSB da además la diferencia regular (β1)
raices_estacionales = not (rech['t_Π2'] and rech['F_Π3..Π12'] and rech['t_β2'])
D_pruebas = int(raices_estacionales)
ocsb_conclusion = {(True, True): 'ninguna diferencia', (False, True): 'solo ∇', (True, False): 'solo ∇12',
                   (False, False): '∇∇12'}[(bool(rech['t_β1']), bool(rech['t_β2']))]

#=== Determinista contra estocástica estacionaria ===========
# Tres evidencias: (1) la FAC de ∇ℓ en 12, 24, 36 y 48 contra el decaimiento geométrico r12^k de
# un SAR(1); (2) un SARMA(1,1) estacional que empuja Φ y Θ a 1 a la vez; (3) la prueba F de
# interacción mes × periodo (2015-2019 contra 2022-2025, sin la pandemia).
w1 = diferenciar(y, 1, 0)
fac_w1 = pruebas.fac_facp(w1, 48, cfg.ALPHA).set_index('k').loc[[12, 24, 36, 48]]
r_est = fac_w1['fac'].to_dict()
decaimiento = pd.DataFrame({'k': list(r_est), 'fac_observada': list(r_est.values()),
                            'fac_SAR1': [r_est[12] ** (k // 12) for k in r_est], 'banda_fac': fac_w1['banda_fac'].values})
fac_no_decae = r_est[48] >= r_est[12] / 2
sarma = ajustar(y, especificacion((1, 1, 0), (1, 0, 1), True))
par_sarma = tabla_parametros(sarma).set_index('parametro')['estimacion']
sarma_frontera = par_sarma['Φ1'] > 0.95 and par_sarma['Θ1'] > 0.9
interaccion, medias_periodo = pruebas.anova_interaccion(w1, cfg.PERIODOS_INTERACCION, cfg.ALPHA)
votos = {'FAC estacional sin decaimiento geométrico': fac_no_decae,
         'SARMA(1,1) estacional con Φ y Θ cerca de 1': sarma_frontera,
         'Patrón mensual estable (interacción no significativa)': not interaccion['rechaza']}
if raices_estacionales:
    tipo = 'raíz unitaria estacional'
else:
    tipo = 'determinista' if sum(votos.values()) >= 2 else 'estocástica estacionaria'
evidencia = pd.DataFrame({'evidencia': list(votos), 'apunta_a_determinista': list(votos.values())})
evidencia['detalle'] = [
    'r(12,24,36,48) = ' + ', '.join(f'{v:.2f}' for v in r_est.values()) + '; SAR(1): '
    + ', '.join(f'{v:.2f}' for v in decaimiento['fac_SAR1']),
    f"Φ1 = {par_sarma['Φ1']:.3f}, Θ1 = {par_sarma['Θ1']:.3f}",
    f"F({interaccion['gl1']}, {interaccion['gl2']}) = {interaccion['F']:.2f}, p = {interaccion['valor_p']:.3f}"]

#=== Decisión de d, D y constante ============================
# D sale de las pruebas de raíces estacionales. d: entre las versiones con ese D que ADF y KPSS
# declaran estacionarias se elige la de menor desviación estándar (Guerrero 4.1.5 y 5.2.3).
D = cfg.D_ESTACIONAL_FORZADO if cfg.D_ESTACIONAL_FORZADO is not None else D_pruebas
estacionarias = tabla[(tabla['conclusion'] == 'Estacionaria') & (tabla['D'] == D)]
elegida = estacionarias.loc[estacionarias['desv_est'].idxmin()]
d = cfg.D_REGULAR_FORZADO if cfg.D_REGULAR_FORZADO is not None else int(elegida['d'])
tabla['elegida'] = (tabla['d'] == d) & (tabla['D'] == D)
tabla['minima_varianza'] = tabla['desv_est'] == tabla['desv_est'].min()

# Constante: t de la media con Var(W̄) ≈ (s²/n)(1 + 2 Σ r_k), sumando los rezagos significativos de la FAC
w = diferenciar(y, d, D)
fac_w = pruebas.fac_facp(w, cfg.REZAGOS_FAC, cfg.ALPHA)
rezagos_sig = fac_w.loc[fac_w['fac'].abs() > fac_w['banda_fac'], 'k'].tolist()
media = pruebas.prueba_t_media_corregida(w, rezagos_sig, cfg.ALPHA)
constante = bool(media['rechaza']) and d + D == 1   # con d + D >= 2 una constante sería tendencia polinomial

# Estacionalidad sobre la serie ya estacionaria: FAC en 12, 24 y 36 y prueba F por mes
anova, medias = pruebas.anova_meses(w, cfg.ALPHA)
fac = pruebas.fac_facp(w, 36, cfg.ALPHA)
estacional = fac.set_index('k').loc[[12, 24, 36], ['fac', 'banda_fac', 'facp', 'banda_facp']]

#=== Resultados ==============================================
guardar_tabla(tabla, '03_estacionariedad', index=False)
guardar_tabla(pd.DataFrame([{**anova, 'decision': pruebas.decision(anova['rechaza'], cfg.ALPHA)}]),
              '03_prueba_F_meses', index=False)
medias.index.name = 'mes'
guardar_tabla(medias, '03_medias_mensuales')
guardar_tabla(estacional, '03_fac_rezagos_estacionales')
guardar_tabla(pd.DataFrame([{**media, 'serie': ETIQUETAS[(d, D)], 'constante_en_modelo': constante}]),
              '03_prueba_t_constante', index=False)
guardar_tabla(pd.concat([tabla_hegy, tabla_ocsb]), '03_raices_estacionales', index=False)
guardar_tabla(pd.concat([rez_hegy.assign(prueba='HEGY'), rez_ocsb.assign(prueba='OCSB')]), '03_rezagos_estacionales',
              index=False)
guardar_tabla(decaimiento, '03_fac_decaimiento', index=False)
guardar_tabla(pd.DataFrame([interaccion]), '03_interaccion_mes_periodo', index=False)
guardar_tabla(medias_periodo, '03_medias_mes_periodo')
guardar_tabla(evidencia, '03_tipo_estacionalidad', index=False)
guardar_decisiones(d=d, D=D, constante=constante, media_diferenciada=media['media'],
                   F_meses=anova['F'], F_meses_p=anova['valor_p'], tipo_estacionalidad=tipo,
                   pares_hegy_no_rechazados=pares_no_rechazados, ocsb_conclusion=ocsb_conclusion)

#=== Gráficas ================================================
# Versiones diferenciadas y su FAC: muestra por qué basta con d y D, y la sobrediferenciación
versiones = [(0, 0), (1, 0), (0, 1), (1, 1)]
fig, axes = g.figura('Serie y versiones diferenciadas con su función de autocorrelación',
                     f'INPC en {unidad} (izquierda) y FAC rₖ contra el rezago k en meses (derecha), entrenamiento',
                     4, 2, figsize=(11, 11), gridspec_kw={'width_ratios': [1.35, 1]})
for fila_ax, (dd, DD) in zip(axes, versiones):
    serie = diferenciar(y, dd, DD)
    info = tabla[(tabla['d'] == dd) & (tabla['D'] == DD)].iloc[0]
    color = g.TEAL if info['elegida'] else g.NAVY
    fila_ax[0].plot(serie.index, serie, color=color, lw=1.2)
    if dd + DD:
        fila_ax[0].axhline(0, color=g.CHARCOAL, lw=0.7)
    fila_ax[0].set_title(f"{info['serie']}{'  (elegida)' if info['elegida'] else ''}", color=color)
    fila_ax[0].set_ylabel('Puntos' if lam == 1 else ('100 log' if lam == 0 else 'Escala T'))
    y0, y1 = fila_ax[0].get_ylim()
    fila_ax[0].set_ylim(y0, y1 + 0.3 * (y1 - y0))
    fila_ax[0].text(0.01, 0.96, f"de = {info['desv_est']:.3f}   ADF τ = {info['ADF_tau']:.2f} "
                                f"(1%: {info['ADF_critico_1%']:.2f})   KPSS η = {info['KPSS_eta']:.3f} "
                                f"(1%: {info['KPSS_critico_1%']:.3f})   → {info['conclusion'].lower()}",
                    transform=fila_ax[0].transAxes, fontsize=7.6, color=g.CHARCOAL, va='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
    g.eje_fechas(fila_ax[0], 24)
    f = pruebas.fac_facp(serie, 36, cfg.ALPHA)
    g.grafica_fac(fila_ax[1], f['fac'].values, f['banda_fac'].values, f"FAC de {info['serie']}", 'rₖ')
    if fila_ax is not axes[-1]:
        fila_ax[1].set_xlabel('')
axes[-1][0].set_xlabel('Mes')
g.guardar(fig, '03_versiones_diferenciadas',
          nota='Nota: bandas de Bartlett al 95% en la FAC; en rojo los rezagos fuera de la banda. ADF y KPSS al 1%; '
               '"elegida" = versión estacionaria con menor desviación estándar (Guerrero 4.1.2 y 5.2).')

# Medias por mes de la serie estacionaria con intervalos al 95%
fig, ax = g.figura(f'Medias por mes de {ETIQUETAS[(d, D)]}: prueba F de igualdad de medias',
                   f'Cambio mensual del INPC en {unidad}, promedio {z_train.index[0].year}–{z_train.index[-1].year} '
                   'con intervalos al 95%', figsize=(10, 5))
x = np.arange(1, 13)
fuera = (medias['ls'] < w.mean()) | (medias['li'] > w.mean())
ax.errorbar(x, medias['mean'], yerr=[medias['mean'] - medias['li'], medias['ls'] - medias['mean']], fmt='none',
            ecolor=g.TEAL, elinewidth=2, capsize=4)
ax.scatter(x, medias['mean'], color=np.where(fuera, g.RED, g.NAVY), s=45, zorder=3)
ax.axhline(w.mean(), color=g.GOLD, lw=1.4, ls='--', label=f'Media general = {w.mean():.3f}')
ax.axhline(0, color=g.CHARCOAL, lw=0.7)
ax.set_xticks(x, [m.capitalize() for m in g.MESES])
ax.set_xlabel('Mes')
ax.set_ylabel('Cambio mensual (puntos)' if lam == 1 else ('Cambio mensual (≈ %)' if lam == 0 else 'Cambio mensual'))
ax.legend(loc='upper center')
ax.text(0.99, 0.04, f"F({anova['gl1']}, {anova['gl2']}) = {anova['F']:.2f}, valor p = {anova['valor_p']:.2g}\n"
                    f"{pruebas.decision(anova['rechaza'], cfg.ALPHA)}: hay estacionalidad",
        transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
        bbox=dict(facecolor='white', edgecolor=g.GRID_GRIS))
g.guardar(fig, '03_medias_mensuales',
          nota='Nota: en rojo los meses cuyo intervalo no contiene a la media general. Intervalos con la varianza '
               'combinada del ANOVA.')

# Raíces unitarias estacionales: distribución Monte Carlo bajo H0, región de rechazo al 1% y estadístico observado
pruebas_fig = pd.concat([tabla_hegy, tabla_ocsb]).reset_index(drop=True)
fig, axes = g.figura('Raíces unitarias estacionales: HEGY (Franses) y OCSB',
                     f'Distribución de cada estadístico bajo H0 ({cfg.R_MC_ESTACIONAL:,} series simuladas con el mismo n, '
                     'términos deterministas y rezagos), ℓₜ de entrenamiento', 3, 4, figsize=(12, 8.6))
for ax, (_, f) in zip(axes.flat, pruebas_fig.iterrows()):
    sim = (mc_hegy if f['prueba'].startswith('HEGY') else mc_ocsb)[f['estadistico']].values
    izq = f['estadistico'].startswith('t_')
    lo, hi = np.quantile(sim, [0.0005, 0.9995])
    lo, hi = min(lo, f['observado']), max(hi, f['observado'])
    margen = 0.06 * (hi - lo)
    ax.hist(sim[(sim >= lo) & (sim <= hi)], bins=60, density=True, color=g.TEAL, alpha=0.45)
    ax.axvspan(lo - margen if izq else f['critico_1%'], f['critico_1%'] if izq else hi + margen,
               color=g.RED, alpha=0.18, lw=0)
    ax.axvline(f['observado'], color=g.GOLD, ls='--', lw=2)
    ax.set_xlim(lo - margen, hi + margen)
    ax.set_yticks([])
    ax.grid(axis='y', visible=False)
    nombre = f['estadistico'].replace('_', '(', 1) + ')' if izq else 'F(' + f['estadistico'][2:].replace('Π', 'Π', 1) + ')'
    ax.set_title(f"{'OCSB' if f['prueba'] == 'OCSB' else 'HEGY'}: {nombre}", fontsize=9.5,
                 color=g.RED if f['rechaza'] else g.NAVY)
    ax.text(0.98 if izq else 0.02, 0.96, f"{f['H0']}\nobs. = {f['observado']:.2f}; 1%: {f['critico_1%']:.2f}\n"
                                       f"p = {f['valor_p_MC']:.4f}", transform=ax.transAxes, fontsize=7.2,
            ha='right' if izq else 'left', va='top', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1))
for ax in axes.flat[len(pruebas_fig):]:
    ax.set_visible(False)
g.guardar(fig, '03_raices_estacionales',
          nota=f'Nota: en rojo la región de rechazo al 1% (cola izquierda para t, derecha para F); línea punteada = estadístico '
               f'observado; título en rojo si se rechaza H0.\nHEGY con indicadoras mensuales{" y tendencia" if cfg.HEGY_TENDENCIA else ""}'
               f' y {k_hegy} rezagos; OCSB con indicadoras y {k_ocsb} rezagos (Guerrero, ec. 5.4.24 y 5.4.33).')

# Estabilidad del patrón: ∇ℓ de cada mes, año por año, con la media de cada periodo
fig, axes = g.figura('Estabilidad del patrón estacional: cambio mensual de cada mes, año por año',
                     f'{ETIQUETAS[(1, 0)]} en % por mes calendario; medias de {" y ".join(cfg.PERIODOS_INTERACCION)}',
                     3, 4, figsize=(12, 8), sharey=True)
anios = np.arange(w1.index.year.min(), w1.index.year.max() + 1)
colores = [g.GOLD, g.BLUE]
for mes, ax in enumerate(axes.flat, start=1):
    serie = w1[w1.index.month == mes]
    ax.axvspan(2019.5, 2021.5, color=g.GRID_GRIS, alpha=0.7, lw=0)
    ax.plot(serie.index.year, serie.values, color=g.NAVY, lw=1.2, marker='o', ms=3)
    for (nombre, (ini, fin)), color in zip(cfg.PERIODOS_INTERACCION.items(), colores):
        ax.hlines(medias_periodo.loc[mes, nombre], pd.Timestamp(ini).year - 0.3, pd.Timestamp(fin).year + 0.3,
                  color=color, lw=2.2, label=f'Media {nombre}')
    ax.axhline(0, color=g.CHARCOAL, lw=0.6)
    ax.set_title(g.MESES[mes - 1].capitalize(), fontsize=10)
    ax.set_xticks([2015, 2018, 2021, 2024], ['15', '18', '21', '24'])
for ax in axes[:, 0]:
    ax.set_ylabel('Cambio mensual (≈ %)')
axes[-1, -1].legend(loc='lower left', fontsize=7.5)
g.guardar(fig, '03_patron_mensual',
          nota=f"Nota: sombreado gris = 2020-2021, excluidos de la prueba. Prueba F de interacción mes × periodo: "
               f"F({interaccion['gl1']}, {interaccion['gl2']}) = {interaccion['F']:.2f}, p = {interaccion['valor_p']:.3f} "
               f"({'se rechaza' if interaccion['rechaza'] else 'no se rechaza'} H0 al {cfg.ALPHA:.0%}: patrón mensual "
               f"{'distinto' if interaccion['rechaza'] else 'estable'} entre periodos).")

print(f'Paso 3 listo: d = {d}, D = {D}, constante = {constante} (t clásica = {media["t_clasica"]:.2f}, '
      f'corregida = {media["t_corregida"]:.2f}); F por mes = {anova["F"]:.2f} (p = {anova["valor_p"]:.2g}).')
print(pd.concat([tabla_hegy, tabla_ocsb])[['estadistico', 'observado', 'critico_1%', 'valor_p_MC', 'rechaza']]
      .round(4).to_string(index=False))
print(f'Rezagos: HEGY {k_hegy}, OCSB {k_ocsb}. Pares HEGY sin rechazo: {pares_no_rechazados}. OCSB: {ocsb_conclusion}.')
print(f'Tipo de estacionalidad: {tipo}.\n' + evidencia.to_string(index=False))
