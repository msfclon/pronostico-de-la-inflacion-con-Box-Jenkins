"""Paso 5. Estimación por máxima verosimilitud exacta del modelo base (Ref sin intervenciones):
∇ℓ_t = Σ δ_j D_jt + u_t, (1 - φ1 B) u_t = a_t. Prueba de Wald para cada parámetro. Este modelo sirve
para detectar los atípicos (Paso 6) y medir el efecto de los eventos (Paso 7)."""

#=== Librerías ===============================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as cfg
from utils.modelos import (ajustar, correlaciones, criterios, especificacion, guardar_decisiones, guardar_tabla,
                           muestras, nombre_modelo, requiere, tabla_parametros, transformar)

#=== Análisis ================================================
if __name__ == '__main__':
    dec = requiere('lambda_', 'd', 'D')
    _, z_train, _, _ = muestras()
    y = transformar(z_train, dec['lambda_'])
    spec_base = especificacion(**cfg.ESPEC_FINAL)
    res = ajustar(y, spec_base)
    parametros = tabla_parametros(res)
    crit = pd.DataFrame([{'modelo': nombre_modelo(spec_base), 'sigma2_a': res.params['sigma2'], **criterios(res),
                          'convergio': bool(res.mle_retvals.get('converged', True))}])

    #=== Resultados ==========================================
    guardar_tabla(parametros, '05_parametros', index=False)
    guardar_tabla(crit, '05_criterios', index=False)
    guardar_tabla(correlaciones(res), '05_correlaciones')
    guardar_decisiones(spec_base=spec_base)
    print('Paso 5 listo:\n' + parametros.round(4).to_string(index=False))
    print(crit.round(3).to_string(index=False))
