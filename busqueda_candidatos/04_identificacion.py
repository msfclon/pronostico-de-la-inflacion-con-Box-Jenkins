"""Paso 4. Identificación: FAC y FACP de la serie estacionaria y modelos candidatos."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import pandas as pd

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import candidatos_config, etiqueta as etiqueta_modelo, guardar_tabla, muestras, requiere, simbolo, transformar

#=== Datos ===================================================
dec = requiere('lambda_', 'd', 'D')
_, z_train, _, _ = muestras()
y = transformar(z_train, dec['lambda_'])
w = y.copy()
for _ in range(dec['D']):
    w = w.diff(cfg.S)
for _ in range(dec['d']):
    w = w.diff()
w = w.dropna()
etiqueta = {(1, 0): '∇T(Zₜ)', (1, 1): '∇∇₁₂T(Zₜ)', (0, 1): '∇₁₂T(Zₜ)', (0, 0): 'T(Zₜ)'}.get((dec['d'], dec['D']), 'Wₜ').replace('T(Zₜ)', simbolo(dec['lambda_']))

#=== Análisis ================================================
fac = pruebas.fac_facp(w, cfg.REZAGOS_FAC, cfg.ALPHA)
fac['fac_significativa'] = fac['fac'].abs() > fac['banda_fac']
fac['facp_significativa'] = fac['facp'].abs() > fac['banda_facp']

# Identificación complementaria según el tipo de estacionalidad del Paso 3: FAC/FACP de ∇∇12ℓ (candidatos
# con ∇12 y MA estacional) y de ∇ℓ sin sus medias mensuales (ARMA regular de la referencia determinista)
s = simbolo(dec['lambda_'])
w_d12 = y.diff().diff(cfg.S).dropna()
w_sin = w - w.groupby(w.index.month).transform('mean')
alternativas = {f'∇∇₁₂{s}': pruebas.fac_facp(w_d12, 36, cfg.ALPHA),
                f'{etiqueta} menos sus medias mensuales': pruebas.fac_facp(w_sin, 36, cfg.ALPHA)}

candidatos = pd.DataFrame([{'modelo': etiqueta_modelo(k) if k == cfg.CLAVE_REFERENCIA else k, 'orden': v['orden'],
                            'estacional': v['estacional'], 'constante': v.get('constante', dec['constante']),
                            'indicadoras_mensuales': v.get('mensuales', False), 'justificacion': v.get('motivo', '')}
                           for k, v in candidatos_config().items()])
otros_D = [k for k, v in cfg.CANDIDATOS.items() if v['estacional'][1] != dec['D']]
if otros_D:
    print(f'Candidatos con D distinto al del Paso 3 (estacionalidad {dec.get("tipo_estacionalidad", "")}): {otros_D}.')

#=== Resultados ==============================================
guardar_tabla(fac, '04_fac_facp', index=False)
guardar_tabla(candidatos, '04_candidatos', index=False)
guardar_tabla(pd.concat({k: v for k, v in alternativas.items()}, names=['serie', 'fila']), '04_fac_facp_alternativas')

#=== Gráficas ================================================
fig, (ax1, ax2) = g.figura(f'FAC y FACP de {etiqueta}: identificación del modelo',
                           f'Autocorrelación contra el rezago k en meses, entrenamiento (n = {len(w)}); '
                           'bandas al 95%', 2, 1, figsize=(11, 7.5))
g.grafica_fac(ax1, fac['fac'].values, fac['banda_fac'].values, 'Función de autocorrelación (FAC)', 'rₖ',
              marcar=(12, 24, 36, 48))
g.grafica_fac(ax2, fac['facp'].values, fac['banda_facp'].values, 'Función de autocorrelación parcial (FACP)', 'φₖₖ',
              marcar=(12, 24, 36, 48))
for ax, col in [(ax1, 'fac'), (ax2, 'facp')]:
    sig = fac[fac[f'{col}_significativa']]
    for _, f in sig.iterrows():
        ax.annotate(f"{f[col]:.2f}", xy=(f['k'], f[col]), xytext=(0, 4 if f[col] > 0 else -11),
                    textcoords='offset points', ha='center', fontsize=7.5, color=g.RED)
ax1.set_xlabel('')
g.guardar(fig, '04_fac_facp',
          nota='Nota: FAC con bandas de Bartlett (crecen con k) y FACP con ±1.96/√n; en rojo los rezagos significativos '
               'al 5%. Las líneas punteadas marcan los rezagos estacionales.')

fig, axes = g.figura('FAC y FACP complementarias para los candidatos con ∇₁₂ y la referencia determinista',
                     f'Autocorrelación contra el rezago k en meses, entrenamiento; bandas al 95%', 2, 2, figsize=(11, 7.5))
for fila_ax, (nombre, f) in zip(axes, alternativas.items()):
    g.grafica_fac(fila_ax[0], f['fac'].values, f['banda_fac'].values, f'FAC de {nombre}', 'rₖ')
    g.grafica_fac(fila_ax[1], f['facp'].values, f['banda_facp'].values, f'FACP de {nombre}', 'φₖₖ')
    for ax, col, banda in [(fila_ax[0], 'fac', 'banda_fac'), (fila_ax[1], 'facp', 'banda_facp')]:
        for _, r in f[f[col].abs() > f[banda]].iterrows():
            ax.annotate(f"{r[col]:.2f}", xy=(r['k'], r[col]), xytext=(0, 4 if r[col] > 0 else -11),
                        textcoords='offset points', ha='center', fontsize=7.5, color=g.RED)
for ax in axes[0]:
    ax.set_xlabel('')
g.guardar(fig, '04_fac_facp_alternativas',
          nota='Nota: arriba, ∇∇₁₂ℓₜ (candidatos G y H, sin constante); abajo, ∇ℓₜ menos la media de su mes calendario '
               '(referencia determinista).\nEn rojo los rezagos significativos al 5%.')

sig_fac = fac.loc[fac['fac_significativa'], 'k'].tolist()
sig_facp = fac.loc[fac['facp_significativa'], 'k'].tolist()
print(f'Paso 4 listo: FAC significativa en {sig_fac}; FACP significativa en {sig_facp}.')
