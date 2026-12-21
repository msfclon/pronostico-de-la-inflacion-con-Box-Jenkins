"""Paleta, estilo y funciones de gráficas comunes a todos los pasos."""

#=== Librerías ===============================================
import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from config import DIR_FIGURAS, DIR_FIGURAS_REPORTE, DPI, FIGURAS_REPORTE, FUENTE

#=== Paleta de colores =======================================
GOLD      = '#B6A269'
NAVY      = '#041E42'
CHARCOAL  = '#222A35'
TEAL      = '#339989'
BLUE      = '#0F6FF5'
RED       = '#F8696B'
GRID_GRIS = '#E2E8F0'

# Transparencia de TEAL por nivel de confianza: más claro conforme crece la confianza
ALPHA_NIVEL = {0.50: 0.55, 0.80: 0.33, 0.95: 0.16, 0.99: 0.08}
MESES = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic']


#=== Estilo ==================================================
def estilo():
    """Aplica el estilo único de todas las figuras del proyecto."""
    plt.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'axes.prop_cycle': plt.cycler(color=[NAVY, GOLD, TEAL, BLUE, RED, CHARCOAL]),
        'axes.edgecolor': CHARCOAL, 'axes.labelcolor': CHARCOAL, 'text.color': CHARCOAL,
        'xtick.color': CHARCOAL, 'ytick.color': CHARCOAL,
        'axes.grid': True, 'grid.color': GRID_GRIS, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titleweight': 'bold', 'axes.titlecolor': NAVY, 'axes.titlelocation': 'left',
        'axes.titlesize': 11, 'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.frameon': False, 'legend.fontsize': 9, 'font.family': 'DejaVu Sans',
        'axes.formatter.use_locale': False,
    })


def fecha_es(fecha):
    """Fecha en formato mes-año en español (ene-25)."""
    return f'{MESES[fecha.month - 1]}-{fecha.year % 100:02d}'


def eje_fechas(ax, meses=None):
    """Etiquetas del eje x en formato ene-25. meses = separación entre marcas."""
    if meses is None:
        x0, x1 = ax.get_xlim()
        rango = (x1 - x0) / 30.4
        meses = 12 if rango > 60 else 6 if rango > 30 else 3 if rango > 14 else 2 if rango > 8 else 1
    if meses % 12 == 0:
        ax.xaxis.set_major_locator(mdates.YearLocator(base=meses // 12, month=1))
    elif 12 % meses == 0:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=range(1, 13, meses)))
    else:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=meses))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: fecha_es(mdates.num2date(x))))


def figura(titulo, subtitulo, nrows=1, ncols=1, figsize=(10, 5.2), **kw):
    """Crea la figura con título y subtítulo (unidades) alineados a la izquierda."""
    estilo()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **kw)
    fig._titulos = (titulo, subtitulo)
    return fig, axes


def guardar(fig, nombre, nota=None):
    """Agrega títulos, nota y fuente, y exporta en PNG a 300 dpi. Con FIGURAS_REPORTE guarda además
    una copia sin esos textos en DIR_FIGURAS_REPORTE: en los reportes el título, la nota y la fuente
    los pone LaTeX, como en el formato de cuadros y gráficas del reporte del FIX."""
    titulo, subtitulo = fig._titulos
    if FIGURAS_REPORTE:
        DIR_FIGURAS_REPORTE.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(DIR_FIGURAS_REPORTE / f'{nombre}.png', dpi=DPI)
    alto = fig.get_size_inches()[1]
    pie = (nota + '\n' if nota else '') + FUENTE
    n_lineas = pie.count('\n') + 1
    fig.tight_layout(rect=(0, (0.12 + 0.17 * n_lineas) / alto, 1, 1 - 0.72 / alto))
    fig.text(0.012, 1 - 0.12 / alto, titulo, ha='left', va='top', fontsize=13.5,
             fontweight='bold', color=NAVY)
    fig.text(0.012, 1 - 0.43 / alto, subtitulo, ha='left', va='top', fontsize=10, color=CHARCOAL)
    fig.text(0.012, 0.06 / alto, pie, ha='left', va='bottom', fontsize=8, color=CHARCOAL,
             linespacing=1.4)
    fig.savefig(DIR_FIGURAS / f'{nombre}.png', dpi=DPI)
    plt.close(fig)


#=== Elementos comunes =======================================
def linea_vertical(ax, fecha, texto, color=CHARCOAL, y=0.97, ha='left'):
    """Línea vertical punteada con una etiqueta (inicio de validación, intervenciones)."""
    ax.axvline(fecha, color=color, ls='--', lw=1)
    ax.annotate(texto, xy=(fecha, y), xycoords=('data', 'axes fraction'), xytext=(4 if ha == 'left' else -4, 0),
                textcoords='offset points', ha=ha, va='top', fontsize=8.5, color=color)


def grafica_fac(ax, valores, bandas, titulo, ylabel, marcar=(12, 24, 36)):
    """FAC o FACP en barras con bandas de significancia; resalta los rezagos estacionales
    y en RED los valores que salen de las bandas.
    valores: r_k para k = 1..K; bandas: semiancho de la banda (escalar o arreglo de K)."""
    k = np.arange(1, len(valores) + 1)
    bandas = np.broadcast_to(bandas, valores.shape)
    fuera = np.abs(valores) > bandas
    ax.vlines(k, 0, valores, color=np.where(fuera, RED, NAVY), lw=2.2)
    ax.fill_between(k, -bandas, bandas, color=TEAL, alpha=0.15, step='mid', lw=0,
                    label='Banda al 95%')
    ax.axhline(0, color=CHARCOAL, lw=0.8)
    for m in marcar:
        if m <= len(valores):
            ax.axvline(m, color=GOLD, lw=1, ls=':', zorder=0)
            ax.annotate(f'k={m}', xy=(m, 1), xycoords=('data', 'axes fraction'), ha='center',
                        va='bottom', fontsize=7.5, color=GOLD)
    ax.set_xlim(0.3, len(valores) + 0.7)
    lim = max(0.5, np.nanmax(np.abs(valores)) * 1.15)
    ax.set_ylim(-lim, lim)
    ax.set_title(titulo, pad=14)
    ax.set_xlabel('Rezago k (meses)')
    ax.set_ylabel(ylabel)


def abanico(ax, fechas, cuadro, niveles, sufijo='', color=TEAL):
    """Bandas de intervalos de predicción (de la más ancha a la más angosta).
    cuadro tiene columnas f'li_{nivel}{sufijo}' y f'ls_{nivel}{sufijo}'."""
    for nivel in sorted(niveles, reverse=True):
        ax.fill_between(fechas, cuadro[f'li_{int(nivel*100)}{sufijo}'], cuadro[f'ls_{int(nivel*100)}{sufijo}'],
                        color=color, alpha=ALPHA_NIVEL.get(nivel, 0.2), lw=0,
                        label=f'Intervalo al {int(nivel*100)}%')
