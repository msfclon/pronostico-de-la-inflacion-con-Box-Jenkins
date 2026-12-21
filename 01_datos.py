"""Paso 1. Datos: INPC general (SP1), inflación interanual y división entrenamiento/validación."""

#=== Librerías ===============================================
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import config as cfg
from utils import graficas as g
from utils.modelos import guardar_tabla


#=== Funciones ===============================================
def localizar_archivo():
    """Usa datos/inpc_banxico.xlsx; si no existe, busca un Excel/CSV del INPC en la carpeta
    superior y en Descargas y lo copia a datos/."""
    if cfg.ARCHIVO_CRUDO.exists():
        return cfg.ARCHIVO_CRUDO
    for carpeta in cfg.CARPETAS_BUSQUEDA:
        for patron in cfg.PATRONES_CRUDO:
            for archivo in sorted(Path(carpeta).glob(patron)):
                if leer_sie(archivo) is not None:
                    cfg.DIR_DATOS.mkdir(parents=True, exist_ok=True)
                    destino = cfg.DIR_DATOS / f'inpc_banxico{archivo.suffix}'
                    shutil.copy2(archivo, destino)
                    return destino
    raise SystemExit(
        'No se encontró el INPC. Descarga del SIE de Banxico (https://www.banxico.org.mx/SieInternet/) '
        'la serie SP1, "Índice Nacional de Precios al Consumidor, Índice General", mensual, en niveles, '
        f'desde enero de 2014, en formato Excel, y guárdala como:\n  {cfg.ARCHIVO_CRUDO}')


def leer_sie(archivo):
    """Lee un archivo del SIE: busca la fila de encabezados que empieza con 'Fecha' y la
    columna con la clave de la serie. Regresa None si el archivo no la contiene."""
    lector = pd.read_csv if archivo.suffix.lower() == '.csv' else pd.read_excel
    try:
        crudo = lector(archivo, header=None)
    except Exception:
        return None
    filas = crudo.index[crudo.iloc[:, 0].astype(str).str.strip() == 'Fecha']
    if len(filas) == 0:
        return None
    encabezado = crudo.iloc[filas[0]].astype(str).str.strip()
    if cfg.SERIE_ID not in encabezado.values:
        return None
    datos = crudo.iloc[filas[0] + 1:, [0, encabezado.tolist().index(cfg.SERIE_ID)]]
    datos.columns = ['fecha', 'inpc']
    datos['fecha'] = pd.to_datetime(datos['fecha'], dayfirst=True, errors='coerce')
    datos['inpc'] = pd.to_numeric(datos['inpc'], errors='coerce')
    return datos.dropna().set_index('fecha')['inpc'].asfreq('MS')


#=== Datos ===================================================
archivo = localizar_archivo()
inpc = leer_sie(archivo).loc[cfg.INICIO_DESCARGA:].dropna()
if inpc.index.min() > pd.Timestamp(cfg.INICIO_DESCARGA):
    raise SystemExit(f'El archivo empieza en {inpc.index.min():%Y-%m}; se necesita desde {cfg.INICIO_DESCARGA[:7]}.')

# Inflación interanual: pi_t = 100 (INPC_t / INPC_{t-12} - 1)
df = pd.DataFrame({'inpc': inpc, 'inflacion': 100 * (inpc / inpc.shift(cfg.S) - 1)})
df.index.name = 'fecha'

# El último dato se detecta del archivo; la validación son los últimos N_VALIDACION meses
ultimo = df.index[-1]
inicio_valid = ultimo - pd.DateOffset(months=cfg.N_VALIDACION - 1)
df['muestra'] = 'previo'
df.loc[cfg.INICIO_MODELO:, 'muestra'] = 'entrenamiento'
df.loc[inicio_valid:, 'muestra'] = 'validacion'
df.to_csv(cfg.ARCHIVO_PROCESADO, float_format='%.6f')

#=== Resultados ==============================================
modelo = df.loc[cfg.INICIO_MODELO:]
resumen = pd.DataFrame([
    {'muestra': 'Entrenamiento', 'inicio': modelo.index[0], 'fin': inicio_valid - pd.DateOffset(months=1),
     'n': (modelo['muestra'] == 'entrenamiento').sum(), 'uso': 'Identificación, estimación y supuestos'},
    {'muestra': 'Validación', 'inicio': inicio_valid, 'fin': ultimo, 'n': cfg.N_VALIDACION,
     'uso': 'Error de pronóstico fuera de la muestra'},
    {'muestra': 'Muestra completa', 'inicio': modelo.index[0], 'fin': ultimo, 'n': len(modelo),
     'uso': 'Reestimación y pronóstico final'},
])
for c in ('inicio', 'fin'):
    resumen[c] = resumen[c].dt.strftime('%Y-%m')
guardar_tabla(resumen, '01_muestras', index=False)
guardar_tabla(modelo[['inpc', 'inflacion']].describe().T, '01_descriptivos')

#=== Gráficas ================================================
fig, (ax1, ax2) = g.figura('INPC e inflación interanual en México',
                           f'Índice base 2a. quincena de julio de 2018 = 100 y variación anual en %, '
                           f'{g.fecha_es(modelo.index[0])} a {g.fecha_es(ultimo)}',
                           2, 1, figsize=(10, 7.2), sharex=True)
for ax, col, etiqueta in [(ax1, 'inpc', 'Índice (2Q jul 2018 = 100)'), (ax2, 'inflacion', 'Inflación anual (%)')]:
    ax.plot(modelo.index, modelo[col], color=g.NAVY, lw=1.6)
    ax.axvspan(inicio_valid - pd.DateOffset(days=15), ultimo + pd.DateOffset(days=15), color=g.GOLD, alpha=0.15, lw=0)
    ax.set_ylabel(etiqueta)
g.linea_vertical(ax1, inicio_valid - pd.DateOffset(days=15), f'Validación\n{g.fecha_es(inicio_valid)}–{g.fecha_es(ultimo)}',
                 color=g.CHARCOAL, y=0.35, ha='right')
ax2.axhline(cfg.META, color=g.CHARCOAL, lw=0.9, ls='--')
ax2.axhspan(*cfg.BANDA_META, color=g.TEAL, alpha=0.08, lw=0)
ax2.annotate('Meta 3% e intervalo 2%–4%', xy=(modelo.index[50], cfg.BANDA_META[0] + 0.12), fontsize=8, color=g.CHARCOAL)
pico = modelo['inflacion'].idxmax()
ax2.annotate(f'Máximo: {modelo.loc[pico, "inflacion"]:.2f}%\n({g.fecha_es(pico)})', xy=(pico, modelo.loc[pico, 'inflacion']),
             xytext=(25, -8), textcoords='offset points', fontsize=8.5, color=g.CHARCOAL,
             arrowprops=dict(arrowstyle='-', color=g.CHARCOAL, lw=0.7))
ax1.set_title('INPC general (SP1)')
ax2.set_title('Inflación interanual')
ax2.set_xlabel('Mes')
g.eje_fechas(ax2, 12)
g.guardar(fig, '01_inpc_inflacion',
          nota=f'Nota: la franja dorada es la muestra de validación ({cfg.N_VALIDACION} meses); el entrenamiento va de '
               f'{g.fecha_es(modelo.index[0])} a {g.fecha_es(inicio_valid - pd.DateOffset(months=1))}.')

print(f'Paso 1 listo: {archivo.name}, último dato {ultimo:%Y-%m}, entrenamiento n = {resumen.loc[0, "n"]}.')
