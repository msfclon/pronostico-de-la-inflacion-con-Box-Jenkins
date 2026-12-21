# ¿Qué tan lejos puede ver un modelo univariado la inflación en México?

**Pronóstico de la inflación anual a diciembre de 2027 con la metodología Box–Jenkins**

Mario Sánchez Flores · Licenciatura en Actuaría, Universidad de las Américas Puebla (UDLAP) · Diciembre de 2026

[**Reporte técnico (PDF)**](reporte/Reporte_tecnico_inflacion.pdf) · [**Resumen sin tecnicismos (PDF)**](reporte/Resumen_inflacion.pdf)

---

En este proyecto quise saber cuánto se puede anticipar la inflación usando solo la historia del Índice Nacional de Precios al Consumidor (INPC). Trabajé con datos mensuales de Banco de México, de enero de 2015 a noviembre de 2026.

Encontré que los precios siguen un calendario muy estable: suben más en unos meses que en otros, con un patrón parecido cada año. Por eso elegí un ARIMA(1,1,0) sobre el logaritmo del INPC, con una constante para cada mes. También incorporé tres episodios que se salen de lo normal: el alza de las gasolinas en enero de 2017, la caída de precios de abril de 2020 y el repunte de 2021 a 2023.

## Resultado principal

**Espero que la inflación cierre 2026 en 4.08% y 2027 en 3.86%.** La incertidumbre crece rápido: a un año de distancia, el modelo no descarta ni una inflación menor a 2% ni una de 6%.

| | Pronóstico | Intervalo al 95% |
|---|:---:|:---:|
| Diciembre de 2026 | **4.08%** | 3.67% a 4.48% |
| Diciembre de 2027 | **3.86%** | 1.72% a 6.04% |

![Pronóstico de la inflación anual hasta diciembre de 2027](resultados/figuras/10_abanico_inflacion.png)

## ¿Qué tan bien pronostica?

Reservé los últimos doce meses y comparé el modelo con el paseo aleatorio, es decir, con suponer que la inflación se queda en su último valor.

| Error típico (RMSE), en puntos porcentuales | Modelo | Paseo aleatorio |
|---|:---:|:---:|
| A un mes, actualizando cada mes | **0.244** | 0.319 |
| Trayectoria de doce meses, desde noviembre de 2025 | **0.358** | 0.427 |

La ventaja es clara a uno y dos meses, y pequeña a tres y cuatro. Más allá, los datos no alcanzan para afirmar que el modelo sea mejor. Además, usé esos mismos doce meses para comparar especificaciones, así que el error futuro probablemente sea algo mayor.

## Para profundizar

Aquí solo dejo lo esencial. En el [**reporte técnico**](reporte/Reporte_tecnico_inflacion.pdf) explico a detalle cómo elegí la transformación y la forma de modelar la estacionalidad, la estimación, el análisis de intervención, la verificación de supuestos, la comparación con otros modelos, las limitaciones y el cálculo del pronóstico paso a paso.

Si prefieres una lectura corta y sin fórmulas, escribí un [**resumen para público general**](reporte/Resumen_inflacion.pdf).

## Cómo reproducirlo

Con Python 3.12:

```bash
pip install -r requirements.txt
python main.py
```

Los parámetros están en `config.py`. Las tablas y gráficas se guardan en `resultados/`.

## Datos

Banco de México, Sistema de Información Económica (SIE), serie **SP1**: INPC general, base segunda quincena de julio de 2018 = 100. Consultada el 17 de diciembre de 2026.
