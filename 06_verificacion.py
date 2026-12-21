"""Paso 6. Los ocho supuestos del modelo base (sin intervenciones) y sus atípicos, que señalan los
eventos que se analizan en el Paso 7."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
from utils import graficas as g
from utils import pruebas
from utils.modelos import (ajustar, guardar_decisiones, guardar_tabla, k_arma, muestras, nombre_modelo, requiere,
                           residuos, transformar, verificar)


#=== Funciones ===============================================
def grafica_diagnostico(res, atip, nombre_archivo, titulo, subtitulo_extra=''):
    """Residuos estandarizados con bandas ±2 y ±3, FAC y FACP de residuos y valores p de Ljung-Box."""
    a = residuos(res)
    n = len(a)
    ka = k_arma(res.spec)
    fig, axes = g.figura(titulo, f'{nombre_modelo(res.spec)}{subtitulo_extra}; n = {n} residuos', 2, 2, figsize=(11, 8))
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


def guardar_verificacion(res, prefijo, titulo, subtitulo_extra=''):
    """Ocho supuestos: tabla de resumen, detalle, atípicos, Ljung-Box y gráfica de diagnóstico."""
    resumen, detalle, atip, lb = verificar(res)
    guardar_tabla(pd.Series(resumen, name=nombre_modelo(res.spec)).to_frame(), f'{prefijo}_supuestos')
    guardar_tabla(pd.Series(detalle).to_frame('valor'), f'{prefijo}_supuestos_detalle')
    guardar_tabla(atip[atip['atipico']], f'{prefijo}_atipicos')
    guardar_tabla(lb.rename_axis('K'), f'{prefijo}_ljung_box')
    grafica_diagnostico(res, atip, f'{prefijo}_diagnostico', titulo, subtitulo_extra)
    return resumen, detalle, atip


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'spec_base')
    _, z_train, _, _ = muestras()
    y = transformar(z_train, dec['lambda_'])
    res = ajustar(y, dec['spec_base'])
    resumen, detalle, atip = guardar_verificacion(res, '06', 'Modelo base sin intervenciones: diagnóstico de residuos',
                                                  ', entrenamiento')
    atipicos = [f'{f:%Y-%m-%d}' for f in atip.index[atip['atipico']]]
    guardar_decisiones(atipicos_base=atipicos)
    print('Paso 6 listo:\n' + pd.Series(resumen).to_string())
    print(f'Atípicos: {atipicos}')
