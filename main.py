"""Corre todo el proyecto en orden: python main.py

Los pasos 1 a 3 son comunes. Con BUSCAR_CANDIDATOS = False (config.py) los pasos 4 a 10 son los del
modelo final Ref; con True se repite la búsqueda entre candidatos (scripts en busqueda_candidatos/)."""

#=== Librerías ===============================================
import runpy
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

import config as cfg

COMUNES = ['01_datos', '02_transformacion', '03_estacionariedad']
MODELO = ['04_identificacion', '05_estimacion', '06_verificacion', '07_intervencion', '08_normalidad',
          '09_validacion', '10_pronostico']

#=== Ejecución ===============================================
if __name__ == '__main__':
    carpeta_modelo = RAIZ / 'busqueda_candidatos' if cfg.BUSCAR_CANDIDATOS else RAIZ
    if cfg.BUSCAR_CANDIDATOS:
        sys.path.insert(0, str(carpeta_modelo))   # los scripts de la búsqueda se importan entre sí
    pasos = [RAIZ / f'{p}.py' for p in COMUNES] + [carpeta_modelo / f'{p}.py' for p in MODELO]
    for carpeta in (cfg.DIR_DATOS, cfg.DIR_TABLAS, cfg.DIR_FIGURAS):
        carpeta.mkdir(parents=True, exist_ok=True)
    cfg.DECISIONES.unlink(missing_ok=True)      # cada corrida completa reconstruye las decisiones
    inicio = time.time()
    for paso in pasos:
        print(f'\n=== {paso.stem} ' + '=' * (50 - len(paso.stem)))
        t0 = time.time()
        try:
            runpy.run_path(str(paso), run_name='__main__')
        except SystemExit as e:
            if e.code not in (0, None):
                raise
        print(f'({time.time() - t0:.1f} s)')
    print(f'\nProyecto completo en {time.time() - inicio:.0f} s. Tablas en {cfg.DIR_TABLAS}, figuras en {cfg.DIR_FIGURAS}.')
