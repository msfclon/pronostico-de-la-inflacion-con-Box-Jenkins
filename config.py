"""Parámetros del proyecto. Cambiar un valor aquí cambia todo el análisis."""

#=== Librerías ===============================================
from pathlib import Path

#=== Rutas ===================================================
RAIZ        = Path(__file__).resolve().parent
DIR_DATOS   = RAIZ / 'datos'
DIR_TABLAS  = RAIZ / 'resultados' / 'tablas'
DIR_FIGURAS = RAIZ / 'resultados' / 'figuras'
DIR_FIGURAS_REPORTE = DIR_FIGURAS / 'reporte'           # copias sin título ni fuente, para los PDF en LaTeX
DECISIONES  = RAIZ / 'resultados' / 'decisiones.json'   # decisiones que pasan de un paso a otro

ARCHIVO_CRUDO     = DIR_DATOS / 'inpc_banxico.xlsx'       # descarga manual del SIE de Banxico
CARPETAS_BUSQUEDA = [RAIZ.parent, Path.home() / 'Downloads']  # dónde buscar si no está en datos/
PATRONES_CRUDO    = ['inpc*.xlsx', 'inpc*.csv', '*SP1*.xlsx', '*SP1*.csv']
SERIE_ID          = 'SP1'                                 # INPC general, base 2Q jul 2018 = 100
ARCHIVO_PROCESADO = DIR_DATOS / 'inpc_procesado.csv'

#=== Fechas y muestras =======================================
INICIO_DESCARGA = '2014-01-01'   # 2014 solo sirve para la inflación interanual de 2015
INICIO_MODELO   = '2015-01-01'
N_VALIDACION    = 12             # últimos meses reservados para validar
FIN_PRONOSTICO  = '2027-12-01'
S               = 12             # periodo estacional (mensual)

#=== Significancia ===========================================
ALPHA_ESTACIONARIEDAD = 0.01     # ADF y KPSS
ALPHA                 = 0.05     # todas las demás pruebas

#=== Paso 2: Box-Cox =========================================
LAMBDA_REJILLA   = (-3.0, 3.0, 0.01)  # (mínimo, máximo, paso) para la verosimilitud perfil
BOXCOX_DIF       = 1                  # diferencias regulares del modelo de trabajo para estimar lambda
LAMBDA_REDONDEOS = [1.0, 0.0, 0.5, -0.5, -1.0]  # valores "redondos" preferidos si caen en el intervalo
# lambda = 0: el IC [-0.25, 1.15] contiene a 0 y a 1; se desempata a favor del logaritmo porque
# estabiliza la varianza (con lambda = 1 Breusch-Pagan rechaza), da una deriva en % constante y
# hace exacto el intervalo de la inflación interanual a h > 12.
LAMBDA_FORZADA   = 0.0                # fijar lambda a mano (None = regla automática)
ESCALA_LOG       = 100.0              # con lambda = 0 se modela 100 log Z: ∇ ≈ inflación mensual en % y el
                                      # optimizador trabaja con varianza de orden 1 (en log natural no se mueve)

#=== Paso 3: estacionariedad =================================
ADF_CRITERIO     = 'AIC'         # criterio de información para los rezagos del ADF
ADF_MAX_REZAGOS  = None          # None = regla de Schwert: 12 (n/100)^(1/4)
KPSS_REZAGOS     = 'auto'        # 'auto' = Hobijn, Franses y Ooms (1998)
D_REGULAR_FORZADO   = None       # fijar d a mano (None = decisión automática)
D_ESTACIONAL_FORZADO = None      # fijar D a mano (None = decisión automática)
# Tipo de estacionalidad (Guerrero 5.4.2): HEGY en la versión de Franses y OCSB, con valores
# críticos por Monte Carlo bajo H0 (mismo n, términos deterministas y rezagos)
HEGY_TENDENCIA        = True     # ℓ_t tiene tendencia visible: indicadoras mensuales + tendencia
REZAGOS_MAX_ESTACIONAL = 24      # máximo de rezagos de la dependiente hasta lograr ruido blanco
R_MC_ESTACIONAL       = 10_000   # réplicas Monte Carlo bajo H0
PERIODOS_INTERACCION  = {'2015–2019': ('2015-01-01', '2019-12-01'),   # sin 2020-2021 (pandemia)
                         '2022–2025': ('2022-01-01', '2025-12-01')}

#=== Modelo final ============================================
# Ref: ∇ℓ_t con 12 constantes mensuales (cada δ_j es la inflación media del mes j) y un AR(1) regular.
# Las pruebas HEGY y OCSB dan D = 0, la estacionalidad es determinista (Paso 3) y el modelo aerolínea
# de la búsqueda entre candidatos resultó una aproximación de Ref con Θ1 indistinguible de 1.
BUSCAR_CANDIDATOS = False        # True = repetir la búsqueda entre candidatos (scripts en busqueda_candidatos/)
MODELO_FINAL      = 'Ref'
ESPEC_FINAL       = {'orden': (1, 1, 0), 'estacional': (0, 0, 0), 'constante': False, 'mensuales': True}

#=== Paso 4: identificación ==================================
REZAGOS_FAC     = 48
REZAGOS_FAC_REF = 36             # FAC y FACP de ∇ℓ_t menos sus medias mensuales

#=== Búsqueda entre candidatos (solo con BUSCAR_CANDIDATOS = True) =====
# Órdenes (p, d, q) y (P, D, Q); d y D deben coincidir con el Paso 3.
# Justificación de cada candidato en su campo motivo.
CANDIDATOS = {
    'A': {'orden': (1, 1, 0), 'estacional': (1, 0, 0),
          'motivo': 'FACP regular se corta en k=1 (φ22=-0.09); FACP estacional solo significativa en k=12'},
    'B': {'orden': (0, 1, 1), 'estacional': (1, 0, 0),
          'motivo': 'FAC regular se corta en k=1 (r2=0.11); FACP estacional solo significativa en k=12'},
    'C': {'orden': (1, 1, 0), 'estacional': (2, 0, 0),
          'motivo': 'FAC en 12, 24, 36, 48 (0.37, 0.23, 0.21, 0.31) decae más lento que una SAR(1): P=2'},
    'D': {'orden': (0, 1, 1), 'estacional': (2, 0, 0),
          'motivo': 'MA(1) regular con el decaimiento estacional lento de la FAC: P=2'},
    'E': {'orden': (1, 1, 0), 'estacional': (1, 0, 1),
          'motivo': 'FAC estacional lenta y FACP estacional cortada en 12: mixto estacional SARMA(1,1)'},
    'F': {'orden': (0, 1, 1), 'estacional': (1, 0, 1),
          'motivo': 'MA(1) regular con mixto estacional SARMA(1,1)'},
    # Estacionalidad determinista (Paso 3): ∇12 con MA estacional alto se comporta casi como un patrón
    # fijo. Con d + D = 2 no llevan constante (sería una tendencia cuadrática).
    'G': {'orden': (0, 1, 1), 'estacional': (0, 1, 1), 'constante': False,
          'motivo': 'FAC de ∇∇12ℓ: r1 = 0.26 y r12 = -0.46, cortes en 1 y 12: modelo aerolínea'},
    'H': {'orden': (1, 1, 0), 'estacional': (0, 1, 1), 'constante': False,
          'motivo': 'FACP de ∇∇12ℓ cortada en 1 (0.26) y FAC cortada en 12: AR(1) regular con MA estacional'},
}
# Referencia determinista (no es candidato final): indicadoras mensuales + ARMA regular sobre ∇ℓ_t,
# con las intervenciones del primer finalista. FAC/FACP de ∇ℓ_t sin medias mensuales: φ11 = 0.36 y
# φ22 = 0.01, sin correlación en 12, 24 y 36 -> AR(1).
INCLUIR_REFERENCIA_DUMMIES = True
REFERENCIA_DETERMINISTA = {'orden': (1, 1, 0), 'estacional': (0, 0, 0), 'constante': False, 'mensuales': True,
                           'motivo': 'FACP de ∇ℓ sin medias mensuales cortada en 1 (0.36; φ22 = 0.01)'}
CLAVE_REFERENCIA = 'Ref'

MAX_ITER = 1000                  # iteraciones del optimizador de máxima verosimilitud
NUCLEOS  = 12                    # procesos en paralelo (formas de intervención y validación)

#=== Paso 6: verificación ====================================
REZAGOS_LB      = [12, 24, 36]   # Ljung-Box (gl = K - número de parámetros ARMA)
REZAGO_MAX_LB   = 36             # gráfica de valores p de Ljung-Box por rezago
UMBRAL_ATIPICO  = 3.0            # |e*_t| > 3
UMBRAL_CORR     = 0.8            # correlación máxima entre estimadores
UMBRAL_RAIZ     = 1.05           # módulo mínimo de las raíces (1 = círculo unitario)

#=== Paso 7: intervenciones ==================================
# Eventos con causa económica fechable. Solo se modelan si el Paso 6 marca
# un atípico en esa fecha. Formas (Guerrero, cuadro 7.1):
#   'pulso'        eps_t = w P_t                 efecto de un solo mes
#   'escalon'      eps_t = w S_t                 cambio permanente de nivel
#   'decaimiento'  eps_t = w / (1 - dB) P_t      efecto que se disipa
#   'gradual'      eps_t = w / ((1 - dB)∇) P_t   cambio de nivel que llega poco a poco
EVENTOS = {
    '2017-01-01': {'nombre': 'Gasolinazo',
                   'causa': 'Liberalización de precios de gasolinas: alza de 14% a 20% el 1 de enero de 2017'},
    '2020-04-01': {'nombre': 'Pandemia (abril)',
                   'causa': 'Desplome de gasolinas por la caída del petróleo y cierre de actividades por COVID-19'},
    '2020-05-01': {'nombre': 'Pandemia (mayo)',
                   'causa': 'Rebote parcial de gasolinas tras el desplome de abril de 2020'},
}
FORMAS_INTERVENCION = ['pulso', 'escalon', 'decaimiento', 'gradual']
DELTA_REJILLA       = (0.05, 0.95, 0.01)   # rejilla para estimar delta por verosimilitud perfil
H_INTERVENCION      = 12                   # meses para el estadístico C y los errores de pronóstico
# Formas que se comparan con el modelo final (todas las combinaciones de una del gasolinazo y una de 2020)
FORMAS_GASOLINAZO = [[('2017-01-01', 'escalon')], [('2017-01-01', 'pulso')], [('2017-01-01', 'decaimiento')],
                     [('2017-01-01', 'gradual')]]
FORMAS_PANDEMIA   = [[('2020-04-01', 'escalon')], [('2020-04-01', 'pulso')], [('2020-04-01', 'decaimiento')],
                     [('2020-04-01', 'gradual')],
                     [('2020-04-01', 'escalon'), ('2020-05-01', 'pulso')],
                     [('2020-04-01', 'pulso'), ('2020-05-01', 'pulso')],
                     [('2020-04-01', 'escalon'), ('2020-05-01', 'escalon')],
                     [('2020-04-01', 'decaimiento'), ('2020-05-01', 'pulso')]]
# Signo económico de cada evento: el efecto acumulado debe tener este signo en todos los meses
# (gasolinazo: alza de precios; pandemia: caída por gasolinas y cierre de actividades)
SIGNO_EVENTO = {'2017': +1, '2020': -1}
MESES_COHERENCIA = 24                      # meses después del evento en los que se revisa el signo
# Deriva: solo en modelos con constante, si los residuos de este tramo son sistemáticamente positivos
PERIODO_DERIVA      = ('2021-01-01', '2023-12-01')

#=== Paso 8: normalidad ======================================
SEMILLA            = 2026
B_MONTECARLO       = 20_000      # muestras normales para la regla empírica
R_BOOTSTRAP        = 100_000     # trayectorias bootstrap
B_REESTIMACION     = 500         # reestimaciones en el bootstrap con incertidumbre de parámetros
R_POR_REESTIMACION = 200         # trayectorias por reestimación
FORZAR_BOOTSTRAP   = False       # True = usar intervalos bootstrap aunque se cumpla la normalidad aproximada
BOOTSTRAP_ROBUSTEZ = True        # calcular el bootstrap solo para compararlo con los intervalos normales

#=== Paso 9: sobreajuste y especificaciones alternativas ======
SOBREAJUSTE = {'AR(2)': (2, 1, 0), 'ARMA(1,1)': (1, 1, 1)}   # un parámetro más que el AR(1) de Ref
INICIO_ESTABILIDAD = '2021-12-01'          # primer fin de muestra para la estabilidad de los parámetros
# Especificaciones de la búsqueda anterior que se comparan con el modelo final: (carpeta, modelo en ella)
ALTERNATIVAS = {'INPC sin transformar': ('resultados_lambda1', None),
                'SAR(1) multiplicativo': ('resultados_v2_log', None),
                'Modelo aerolínea': ('resultados_v3_G', 'G')}

#=== Paso 9: selección por validación (búsqueda entre candidatos) =====
# Filtro (supuestos del FIX que descalifican) y decisión por el RMSE de la inflación con origen móvil
SUPUESTOS_FILTRO     = ['4. Independencia', '5. Parsimonia', '6. Admisibilidad', '7. Estabilidad']
HORIZONTES_SELECCION = [1, 3, 6, 12]
TOLERANCIA_RMSE      = 0.05      # diferencia relativa por debajo de la cual se desempata
VENTANAS_ERROR       = {'abr–may 2026': ('2026-04-01', '2026-05-01'), 'jun–sep 2026': ('2026-06-01', '2026-09-01')}
DECISIONES_V2        = RAIZ / 'resultados_v2_log' / 'decisiones.json'   # modelo A de la versión anterior

#=== Pasos 9 y 10: pronóstico ================================
NIVELES     = [0.50, 0.80, 0.95]  # intervalos de predicción
META        = 3.0                 # meta de inflación de Banxico (%)
BANDA_META  = (2.0, 4.0)          # intervalo de variabilidad (%)
MESES_HISTORIA = 36               # meses observados que se muestran en los abanicos

#=== Gráficas ================================================
DPI    = 300
FUENTE = 'Fuente: elaboración propia con datos de Banco de México.'
FIGURAS_REPORTE = True           # guardar también la versión sin título, nota ni fuente
