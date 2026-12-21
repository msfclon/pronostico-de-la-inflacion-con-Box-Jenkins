"""Paso 8. Normalidad a fondo de cada modelo que pasa el filtro del Paso 7 (y de la referencia
determinista): sesgo y curtosis, regla empírica por Monte Carlo y decisión entre intervalos
normales y bootstrap. La normalidad no descalifica a ningún modelo; decide cómo se construyen sus
intervalos. El bootstrap del modelo elegido se calcula en los pasos 9 y 10."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import (ajustar, etiqueta, guardar_decisiones, guardar_tabla, muestras, nombre_modelo, requiere,
                           residuos, transformar)

#=== Datos ===================================================
dec = requiere('lambda_', 'specs_intervencion', 'modelos_filtro')
lam = dec['lambda_']
_, z_train, _, _ = muestras()
y = transformar(z_train, lam)
claves = dec['modelos_filtro'] + ([cfg.CLAVE_REFERENCIA] if cfg.CLAVE_REFERENCIA in dec['specs_intervencion'] else [])

#=== Análisis y gráficas por modelo ==========================
# Regla de decisión: simetría (z_S no significativo) y regla empírica en ±2 y ±3 compatibles con normalidad
filas_norm, filas_regla, decisiones = [], [], {}
for k in claves:
    res = ajustar(y, dec['specs_intervencion'][k])
    a = residuos(res)
    n = len(a)
    norm = pruebas.normalidad(a, cfg.ALPHA)
    regla, sim = pruebas.regla_empirica(a, cfg.B_MONTECARLO, cfg.SEMILLA, cfg.ALPHA)
    simetrico = norm['S_p'] >= cfg.ALPHA
    colas_ok = bool(regla.loc[regla['banda'].isin(['±2', '±3']), 'compatible'].all())
    normal_aprox = simetrico and colas_ok
    decisiones[k] = {'normal_aproximada': normal_aprox, 'usar_bootstrap': cfg.FORZAR_BOOTSTRAP or not normal_aprox,
                     'sesgo': norm['S'], 'sesgo_p': norm['S_p'], 'curtosis': norm['K'], 'curtosis_p': norm['K_p'],
                     'SW_p': norm['SW_p'], 'AD_p': norm['AD_p'], 'JB_p': norm['JB_p'],
                     **{f"regla_{r['banda']}": r['pct_observado'] for _, r in regla.iterrows()}}
    for prueba, est, p in [('Shapiro-Wilk', norm['SW'], norm['SW_p']), ('Anderson-Darling', norm['AD'], norm['AD_p']),
                           ('Jarque-Bera', norm['JB'], norm['JB_p']),
                           (f"Sesgo S = {norm['S']:.3f}: z_S = S/√(6/n)", norm['z_S'], norm['S_p']),
                           (f"Curtosis en exceso K = {norm['K']:.3f}: z_K = K/√(24/n)", norm['z_K'], norm['K_p'])]:
        filas_norm.append({'modelo': k, 'prueba': prueba, 'estadistico': est, 'valor_p': p,
                           'decision': pruebas.decision(p < cfg.ALPHA, cfg.ALPHA)})
    filas_regla.append(regla.assign(modelo=k, n=n, normal_aproximada=normal_aprox))

    nombre = f"{etiqueta(k)}: {nombre_modelo(res.spec, corto=True)} con intervención"
    fig, axes = g.figura('Regla empírica de los residuos contra 20,000 muestras normales simuladas',
                         f'{nombre}; porcentaje de residuos estandarizados dentro de ±k desviaciones estándar, n = {n}',
                         1, 3, figsize=(11, 4.6))
    for ax, (_, fila), j in zip(axes, regla.iterrows(), range(3)):
        bordes = (np.arange(n + 2) - 0.5) * 100 / n          # los porcentajes solo toman valores 100 j / n
        ax.hist(sim[:, j], bins=bordes, color=g.TEAL, alpha=0.45, density=True, label='Muestras N(0,1)')
        ax.set_xlim(min(np.percentile(sim[:, j], 0.05), fila['pct_observado']) - 1.5, min(100, sim[:, j].max()) + 1.5)
        ax.axvspan(fila['li_95'], fila['ls_95'], color=g.TEAL, alpha=0.12, lw=0, label='Rango del 95%')
        ax.axvline(fila['pct_teorico'], color=g.CHARCOAL, ls=':', lw=1, label=f"Teórico {fila['pct_teorico']:.2f}%")
        ax.axvline(fila['pct_observado'], color=g.GOLD if fila['compatible'] else g.RED, lw=2.2,
                   label=f"Residuos {fila['pct_observado']:.1f}%")
        ax.set_title(f"Banda {fila['banda']}: {'compatible' if fila['compatible'] else 'no compatible'}",
                     color=g.NAVY if fila['compatible'] else g.RED)
        ax.set_xlabel('% dentro de la banda')
        ax.set_yticks([])
        ax.grid(axis='y', visible=False)
        ax.legend(loc='upper left', fontsize=7.5)
    axes[0].set_ylabel('Densidad')
    g.guardar(fig, f'08_regla_empirica_{k}',
              nota=f"Nota: rango del 95% = percentiles 2.5 y 97.5 de {cfg.B_MONTECARLO:,} muestras N(0,1) de tamaño {n}, "
                   'estandarizadas igual que los residuos.')

    e = (a - a.mean()) / a.std(ddof=1)
    fig, (ax1, ax2) = g.figura('Distribución de los residuos estandarizados',
                               f"{nombre}; S = {norm['S']:.3f} (p = {norm['S_p']:.3f}), "
                               f"K = {norm['K']:.3f} (p = {norm['K_p']:.3f})", 1, 2, figsize=(11, 4.8))
    ax1.hist(e, bins=18, density=True, color=g.NAVY, alpha=0.75, edgecolor='white', label='Residuos')
    xx = np.linspace(-4, 4, 300)
    ax1.plot(xx, stats.norm.pdf(xx), color=g.GOLD, lw=2, label='Densidad N(0,1)')
    ax1.set_xlabel('Residuo estandarizado')
    ax1.set_ylabel('Densidad')
    ax1.set_title('Histograma y densidad normal')
    ax1.legend(loc='upper left')
    (teo, obs), (pend, ord_, _) = stats.probplot(e, dist='norm')
    fuera = np.abs(obs) > cfg.UMBRAL_ATIPICO
    ax2.scatter(teo, obs, s=14, color=np.where(fuera, g.RED, g.NAVY), zorder=3)
    ax2.plot(teo, pend * teo + ord_, color=g.GOLD, lw=1.6, label='Recta de referencia')
    ax2.set_xlabel('Cuantiles de la normal estándar')
    ax2.set_ylabel('Cuantiles de los residuos')
    ax2.set_title('Gráfica cuantil-cuantil')
    ax2.legend(loc='upper left')
    g.guardar(fig, f'08_histograma_qq_{k}',
              nota=f"Nota: SW p = {norm['SW_p']:.3f}, AD p = {norm['AD_p']:.3f}, JB p = {norm['JB_p']:.3f}. Decisión: "
                   f"{'normalidad aproximada, intervalos normales' if normal_aprox else 'intervalos bootstrap'}.")

#=== Resultados ==============================================
guardar_tabla(pd.DataFrame(filas_norm), '08_normalidad', index=False)
guardar_tabla(pd.concat(filas_regla), '08_regla_empirica', index=False)
guardar_decisiones(normalidad=decisiones)
print('Paso 8 listo:\n' + pd.DataFrame(decisiones).T.to_string())
