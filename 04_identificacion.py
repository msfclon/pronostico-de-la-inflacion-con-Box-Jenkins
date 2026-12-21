"""Paso 4. Identificación del modelo final: FAC y FACP de ∇ℓ_t menos sus medias mensuales, con bandas
de Bartlett, y estimaciones preliminares por momentos (Yule-Walker). Con la estacionalidad determinista
del Paso 3, las medias mensuales se quitan antes de identificar el ARMA regular."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import guardar_decisiones, guardar_tabla, muestras, requiere, transformar


#=== Funciones ===============================================
def serie_sin_medias(y, efecto=None):
    """∇ℓ_t (sin el efecto de las intervenciones, si se da) menos la media de su mes calendario."""
    w = (y if efecto is None else y - efecto).diff().dropna()
    return w - w.groupby(w.index.month).transform('mean')


def grafica_identificacion(f, n, nombre, archivo, subtitulo):
    """FAC y FACP con bandas al 95% (Bartlett en la FAC) y los valores significativos anotados."""
    fig, (ax1, ax2) = g.figura(f'FAC y FACP de {nombre}', subtitulo, 2, 1, figsize=(11, 7.2))
    g.grafica_fac(ax1, f['fac'].values, f['banda_fac'].values, 'Función de autocorrelación (FAC)', 'rₖ')
    g.grafica_fac(ax2, f['facp'].values, f['banda_facp'].values, 'Función de autocorrelación parcial (FACP)', 'φₖₖ')
    for ax, col, banda in [(ax1, 'fac', 'banda_fac'), (ax2, 'facp', 'banda_facp')]:
        for _, r in f[f[col].abs() > f[banda]].iterrows():
            ax.annotate(f"{r[col]:.2f}", xy=(r['k'], r[col]), xytext=(0, 4 if r[col] > 0 else -11),
                        textcoords='offset points', ha='center', fontsize=7.5, color=g.RED)
    ax1.set_xlabel('')
    g.guardar(fig, archivo, nota=f'Nota: n = {n}. FAC con bandas de Bartlett, ±1.96 [(1 + 2 Σ r²ⱼ)/n]^(1/2), y FACP con '
                                 '±1.96/√n; en rojo los rezagos significativos al 5%.')


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'd', 'D')
    _, z_train, _, _ = muestras()
    y = transformar(z_train, dec['lambda_'])
    w = serie_sin_medias(y)
    fac = pruebas.fac_facp(w, cfg.REZAGOS_FAC_REF, cfg.ALPHA)
    fac['fac_significativa'] = fac['fac'].abs() > fac['banda_fac']
    fac['facp_significativa'] = fac['facp'].abs() > fac['banda_facp']
    momentos = pruebas.estimaciones_momentos(fac['fac'].values)

    #=== Resultados ==========================================
    guardar_tabla(fac, '04_fac_facp', index=False)
    guardar_tabla(momentos, '04_momentos', index=False)
    guardar_decisiones(fac_significativa=fac.loc[fac['fac_significativa'], 'k'].tolist(),
                       facp_significativa=fac.loc[fac['facp_significativa'], 'k'].tolist())

    #=== Gráficas ============================================
    grafica_identificacion(fac, len(w), '∇ℓₜ menos sus medias mensuales', '04_fac_facp',
                           'Autocorrelación contra el rezago k en meses, entrenamiento, sin intervenciones; bandas al 95%')
    print(f"Paso 4 listo: r1 = {fac['fac'].iloc[0]:.3f}, r2 = {fac['fac'].iloc[1]:.3f}, φ22 = {fac['facp'].iloc[1]:.3f}. "
          f"FAC significativa en {fac.loc[fac['fac_significativa'], 'k'].tolist()}; "
          f"FACP en {fac.loc[fac['facp_significativa'], 'k'].tolist()}.")
    print(momentos.round(4).to_string(index=False))
