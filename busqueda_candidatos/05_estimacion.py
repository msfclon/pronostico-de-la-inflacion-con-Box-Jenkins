"""Paso 5. Estimación por máxima verosimilitud de los modelos candidatos (sin intervenciones)."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import pandas as pd

import config as cfg
from utils.modelos import (ajustar, candidatos_config, correlaciones, criterios, especificacion_candidato,
                           guardar_decisiones, guardar_tabla, muestras, nombre_modelo, requiere, tabla_parametros,
                           transformar)


#=== Funciones ===============================================
def estimar_candidatos(y, constante, intervenciones=(), claves=None):
    """Ajusta los candidatos de config.py (y la referencia determinista). intervenciones: lista común
    o {clave: lista}. Regresa {clave: resultado}."""
    cand = candidatos_config()
    claves = claves or list(cand)
    interv = intervenciones if isinstance(intervenciones, dict) else {k: intervenciones for k in claves}
    return {k: ajustar(y, especificacion_candidato(cand[k], constante, interv.get(k, ()))) for k in claves}


def tablas_estimacion(resultados):
    """Parámetros (notación de Guerrero), criterios de información y correlaciones."""
    par, crit, corr = [], [], []
    for k, res in resultados.items():
        t = tabla_parametros(res)
        t.insert(0, 'modelo', k)
        par.append(t)
        crit.append({'modelo': k, 'especificacion': nombre_modelo(res.spec), 'sigma2_a': res.params['sigma2'],
                     **criterios(res), 'convergio': res.mle_retvals.get('converged', True)})
        c = correlaciones(res).stack().reset_index()
        c.columns = ['parametro_1', 'parametro_2', 'correlacion']
        c.insert(0, 'modelo', k)
        corr.append(c[c['parametro_1'] < c['parametro_2']])
    return pd.concat(par, ignore_index=True), pd.DataFrame(crit), pd.concat(corr, ignore_index=True)


#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'd', 'D', 'constante')
    _, z_train, _, _ = muestras()
    y = transformar(z_train, dec['lambda_'])
    resultados = estimar_candidatos(y, dec['constante'])
    parametros, criterios_tabla, corr = tablas_estimacion(resultados)

    #=== Resultados ==========================================
    guardar_tabla(parametros, '05_parametros', index=False)
    guardar_tabla(criterios_tabla, '05_criterios', index=False)
    guardar_tabla(corr, '05_correlaciones', index=False)
    guardar_decisiones(candidatos={k: r.spec for k, r in resultados.items()})
    print(parametros.round(3).to_string(index=False))

    resumen = criterios_tabla.set_index('modelo')[['especificacion', 'sigma2_a', 'AIC', 'BIC']].round(3)
    print('Paso 5 listo:\n' + resumen.to_string())
