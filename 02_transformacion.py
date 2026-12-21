"""Paso 2. Transformación Box-Cox estimada con la muestra de entrenamiento."""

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
from utils.modelos import guardar_decisiones, guardar_tabla, muestras

#=== Datos ===================================================
_, z_train, _, _ = muestras()
rejilla = np.round(np.arange(cfg.LAMBDA_REJILLA[0], cfg.LAMBDA_REJILLA[1] + 1e-9, cfg.LAMBDA_REJILLA[2]), 4)

#=== Análisis ================================================
# Verosimilitud perfil con el modelo de trabajo ∇T(Z_t) = mu + a_t (principal) y, como
# sensibilidad, con ∇∇12 T(Z_t) = a_t (la diferencia estacional también quita la estacionalidad)
perfil, lam_hat, (li, ls), corte, ll = pruebas.boxcox_perfil(z_train, rejilla, cfg.BOXCOX_DIF, cfg.ALPHA)


def ll_estacional(lam):
    T = pruebas.boxcox(z_train.values, lam)
    w = np.diff(T[cfg.S:] - T[:-cfg.S])
    return -len(w) / 2 * np.log(np.mean(w ** 2)) + (lam - 1) * np.log(z_train.values[cfg.S + 1:]).sum()


ll_s = np.array([ll_estacional(l) for l in rejilla])
i_s = ll_s.argmax()
dentro_s = rejilla[ll_s >= ll_s[i_s] - stats.chi2.ppf(1 - cfg.ALPHA, 1) / 2]

# Regla: si el intervalo contiene a 1 no se transforma; si contiene a 0, logaritmo; si no,
# el valor redondo más cercano a lambda_hat que esté dentro del intervalo (o lambda_hat)
if cfg.LAMBDA_FORZADA is not None:
    lam, motivo = cfg.LAMBDA_FORZADA, 'fijada en config.py'
elif li <= 1 <= ls:
    lam, motivo = 1.0, 'el intervalo contiene a 1: no se transforma'
elif li <= 0 <= ls:
    lam, motivo = 0.0, 'el intervalo contiene a 0: logaritmo'
else:
    redondos = [r for r in cfg.LAMBDA_REDONDEOS if li <= r <= ls]
    lam = min(redondos, key=lambda r: abs(r - lam_hat)) if redondos else round(lam_hat, 2)
    motivo = 'valor redondo dentro del intervalo' if redondos else 'lambda estimada'

# Pruebas de razón de verosimilitudes para valores de referencia: RV = 2[l(lam_hat) - l(lam0)] ~ chi2_1
rv = pd.DataFrame({'lambda_0': cfg.LAMBDA_REDONDEOS,
                   'transformacion': ['Ninguna', 'Logaritmo', 'Raíz cuadrada', 'Inversa de la raíz', 'Inversa']})
rv['RV'] = 2 * (perfil['loglik'].max() - rv['lambda_0'].map(ll))
rv['valor_p'] = stats.chi2.sf(rv['RV'], 1)
rv['decision'] = rv['valor_p'].map(lambda p: pruebas.decision(p < cfg.ALPHA, cfg.ALPHA))

#=== Resultados ==============================================
resumen = pd.DataFrame([
    {'modelo_trabajo': '∇T(Z) = mu + a', 'lambda_hat': lam_hat, 'li_95': li, 'ls_95': ls},
    {'modelo_trabajo': '∇∇12 T(Z) = a', 'lambda_hat': rejilla[i_s], 'li_95': dentro_s.min(), 'ls_95': dentro_s.max()},
])
resumen['contiene_1'] = (resumen['li_95'] <= 1) & (resumen['ls_95'] >= 1)
resumen['contiene_0'] = (resumen['li_95'] <= 0) & (resumen['ls_95'] >= 0)
guardar_tabla(resumen, '02_boxcox_lambda', index=False)
guardar_tabla(rv, '02_boxcox_razon_verosimilitud', index=False)
guardar_tabla(perfil, '02_boxcox_perfil', index=False)
guardar_decisiones(lambda_=lam, lambda_motivo=motivo, lambda_hat=lam_hat, lambda_ic=[li, ls])

#=== Gráficas ================================================
fig, ax = g.figura('Transformación de Box-Cox: log-verosimilitud perfil de λ',
                   f'Muestra de entrenamiento ({g.fecha_es(z_train.index[0])} a {g.fecha_es(z_train.index[-1])}); '
                   'modelo de trabajo ∇T(Zₜ) = μ + aₜ', figsize=(10, 5.2))
ax.plot(perfil['lambda'], perfil['loglik'], color=g.NAVY, lw=1.8, label='Log-verosimilitud perfil ℓ(λ)')
ax.axvspan(li, ls, color=g.TEAL, alpha=0.15, lw=0, label=f'Intervalo al 95%: [{li:.2f}, {ls:.2f}]')
ax.axhline(corte, color=g.TEAL, lw=1, ls='--')
ax.annotate('ℓ(λ̂) − χ²₁(0.95)/2', xy=(-1.55, corte), xytext=(0, 4), textcoords='offset points',
            fontsize=8.5, color=g.TEAL)
ax.axvline(lam_hat, color=g.GOLD, lw=1.6, label=f'λ̂ = {lam_hat:.2f}')
for ref, txt in [(0, 'λ = 0 (logaritmo)'), (1, 'λ = 1 (sin transformar)')]:
    ax.axvline(ref, color=g.CHARCOAL, lw=1, ls=':')
    ax.annotate(txt, xy=(ref, 0.04), xycoords=('data', 'axes fraction'), xytext=(4, 0),
                textcoords='offset points', fontsize=8.5, rotation=90, va='bottom')
ax.set_xlabel('λ')
ax.set_ylabel('Log-verosimilitud perfil')
ax.set_ylim(perfil['loglik'].max() - 25, perfil['loglik'].max() + 3)
ax.set_xlim(-1.6, 2.6)
ax.legend(loc='lower left')
g.guardar(fig, '02_boxcox_perfil',
          nota=f'Nota: decisión: λ = {lam:g} ({motivo}). Con el modelo ∇∇12 el intervalo es '
               f'[{dentro_s.min():.2f}, {dentro_s.max():.2f}] ({"contiene" if dentro_s.min() <= 1 <= dentro_s.max() else "no contiene"} a 1).')

print(f'Paso 2 listo: lambda_hat = {lam_hat:.2f}, IC 95% [{li:.2f}, {ls:.2f}] -> lambda = {lam:g} ({motivo}).')
