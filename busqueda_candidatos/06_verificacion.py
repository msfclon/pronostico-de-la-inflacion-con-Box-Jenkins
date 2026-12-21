"""Paso 6. Verificación de los ocho supuestos para cada candidato (sin intervención), atípicos
y finalistas: todos los candidatos pasan al Paso 7, cada uno con sus propios atípicos."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import importlib

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import (guardar_decisiones, guardar_tabla, k_arma, muestras, nombre_modelo, requiere,
                           residuos, seleccionar, transformar, verificar)

estimacion = importlib.import_module('05_estimacion')


#=== Funciones ===============================================
def grafica_diagnostico(res, clave, atip, nombre_archivo, subtitulo_extra=''):
    """Residuos estandarizados con bandas ±3, FAC y FACP de residuos y valores p de Ljung-Box."""
    a = residuos(res)
    n = len(a)
    ka = k_arma(res.spec)
    fig, axes = g.figura(f'Modelo {clave}: diagnóstico de residuos',
                         f'{nombre_modelo(res.spec)}{subtitulo_extra}; n = {n} residuos', 2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    e = atip['estandarizado']
    ax.plot(e.index, e, color=g.NAVY, lw=1)
    for k, estilo in [(2, ':'), (3, '--')]:
        ax.axhline(k, color=g.CHARCOAL, lw=0.9, ls=estilo)
        ax.axhline(-k, color=g.CHARCOAL, lw=0.9, ls=estilo)
    marcados = atip[atip['atipico']]
    ax.scatter(marcados.index, marcados['estandarizado'], color=g.RED, s=40, zorder=3, label='Atípico (|e| > 3)')
    for f, v in marcados['estandarizado'].items():
        ax.annotate(f'{g.fecha_es(f)}\n{v:+.2f}', xy=(f, v), xytext=(7, 0), textcoords='offset points',
                    fontsize=7.5, color=g.RED, va='bottom' if v > 0 else 'top')
    ax.set_ylim(min(-4, e.min() - 0.8), max(4, e.max() + 0.8))
    ax.set_title('Residuos estandarizados eₜ*')
    ax.set_ylabel('Desviaciones estándar')
    ax.set_xlabel('Mes')
    if not marcados.empty:
        ax.legend(loc='lower left')
    g.eje_fechas(ax, 24)

    f = pruebas.fac_facp(a, cfg.REZAGO_MAX_LB, cfg.ALPHA)
    banda = stats.norm.ppf(1 - cfg.ALPHA / 2) / np.sqrt(n)
    g.grafica_fac(axes[0, 1], f['fac'].values, banda, 'FAC de los residuos', 'rₖ(â)')
    g.grafica_fac(axes[1, 0], f['facp'].values, banda, 'FACP de los residuos', 'φₖₖ(â)')

    ax = axes[1, 1]
    rezagos = list(range(ka + 1, cfg.REZAGO_MAX_LB + 1))
    lb = pruebas.ljung_box(a, rezagos, ka, cfg.ALPHA)
    ax.scatter(rezagos, lb['valor_p'], color=np.where(lb['rechaza'], g.RED, g.NAVY), s=18, zorder=3)
    ax.axhline(cfg.ALPHA, color=g.RED, lw=1, ls='--')
    ax.annotate(f'α = {cfg.ALPHA}', xy=(rezagos[-1], cfg.ALPHA), xytext=(0, 4), textcoords='offset points',
                ha='right', fontsize=8, color=g.RED)
    ax.set_ylim(0, 1.02)
    ax.set_title('Valores p de Ljung-Box')
    ax.set_xlabel('Rezago K (meses)')
    ax.set_ylabel('Valor p')
    g.guardar(fig, nombre_archivo,
              nota=f'Nota: bandas de ±2 (punteada) y ±3 (discontinua) desviaciones estándar; FAC y FACP con ±1.96/√n; '
                   f'Ljung-Box con gl = K − {ka} (parámetros ARMA).')


def verificar_modelos(resultados, prefijo, etiqueta=''):
    """Verifica todos los modelos, guarda tablas y figuras y aplica el criterio de selección."""
    resumenes, detalles, atipicos, lbs = {}, {}, [], []
    for k, res in resultados.items():
        resumenes[k], detalles[k], atip, lb = verificar(res)
        lista = atip[atip['atipico']].copy()
        lista.insert(0, 'modelo', k)
        atipicos.append(lista)
        lb.insert(0, 'modelo', k)
        lbs.append(lb)
        grafica_diagnostico(res, k, atip, f'{prefijo}_diagnostico_{k}', etiqueta)
    tabla = pd.DataFrame(resumenes)
    tabla.columns = [f'{k}: {nombre_modelo(resultados[k].spec, corto=True)}' for k in tabla.columns]
    elegido, orden = seleccionar({k: v for k, v in detalles.items() if k != cfg.CLAVE_REFERENCIA})
    atip_tabla = pd.concat(atipicos)
    atip_tabla.index.name = 'fecha'
    guardar_tabla(tabla, f'{prefijo}_supuestos')
    guardar_tabla(pd.DataFrame(detalles), f'{prefijo}_supuestos_detalle')
    guardar_tabla(atip_tabla, f'{prefijo}_atipicos')
    guardar_tabla(pd.concat(lbs).rename_axis('K'), f'{prefijo}_ljung_box')
    guardar_tabla(orden[['fallas', 'k_arma', 'BIC', 'AIC']], f'{prefijo}_seleccion')
    return elegido, orden, atip_tabla, resumenes, detalles


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'd', 'D', 'constante')
    _, z_train, _, _ = muestras()
    y = transformar(z_train, dec['lambda_'])
    resultados = estimacion.estimar_candidatos(y, dec['constante'])
    elegido, orden, atip, resumenes, _ = verificar_modelos(resultados, '06')

    # Finalistas: todos los candidatos (no la referencia), en el orden del FIX. Una falla sin intervención
    # puede deberse a los atípicos (G y H llevan Θ a 1 sin intervención), así que el filtro se aplica después
    # del Paso 7, con las intervenciones de cada modelo.
    finalistas = list(orden.index)
    atipicos = {k: sorted({f'{f:%Y-%m-%d}' for f in atip[atip['modelo'] == k].index}) for k in resultados}
    guardar_decisiones(finalistas=finalistas, atipicos_paso6=atipicos,
                       specs_sin_intervencion={k: r.spec for k, r in resultados.items()})
    print('Paso 6 listo:\n' + orden[['fallas', 'k_arma', 'BIC']].to_string())
    print(f'Finalistas: {finalistas}. Atípicos: {atipicos}.')
