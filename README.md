# Avance 2: QSVM frente a SVM RBF en cuatro escenarios

Experimento del segundo avance del proyecto semestral de ICC403 Computación y
Programación Cuántica (Universidad de La Frontera, 2026-2), ejecutado el 27 de
noviembre de 2026. Compara un SVM con kernel cuántico (QSVM) y un SVM con kernel
RBF en la identificación de idioma inglés–español. Todo corre en simulación local.

## Resultado en una tabla

F1 macro en prueba, media de 10 particiones de 280 textos:

| Modelo | Base | Textos cortos | Pocos datos | Combinado |
|---|---:|---:|---:|---:|
| SVM RBF, 4 variables | 0,998 | 0,887 | 0,996 | 0,712 |
| QSVM B (ZZ, 4 qubits) | 0,998 | 0,887 | 0,994 | 0,656 |
| QSVM Z (sin entrelazamiento) | 0,998 | 0,892 | 0,997 | 0,706 |
| QSVM R2 (2 repeticiones) | 0,998 | 0,883 | 0,994 | 0,680 |
| SVM RBF, 8 variables | 0,997 | 0,881 | 0,996 | 0,760 |
| QSVM Q8 (ZZ, 8 qubits) | 0,994 | 0,875 | 0,996 | 0,701 |

QSVM B con el kernel estimado (F1 macro): en el escenario base no cambia con
muestreo ni con ruido (0,998). En el combinado pasa de 0,656 (exacto) a 0,599
con 256 shots, 0,639 con 1024, 0,655 con 4096 y 0,613 con ruido.

## Cómo está organizado

El código sigue los paquetes del modelo Quantum-UML del informe:

| Ruta | Papel |
|---|---|
| `preparar_datos.py`, `ejecutar_experimento.py`, `ejecutar_ruido.py`, `generar_informe.py` | Presentación: programas que se ejecutan |
| `qsvm_idioma/logica/` | Lógica clásica: datos, representación del texto y clasificador SVM |
| `qsvm_idioma/clasico_cuantico/` | `SolicitudKernel` (Quantum Request) y `ControladorKernel` (Quantum Driver) |
| `qsvm_idioma/cuantico/` | `FeatureMap` (Quantum): construye los circuitos |
| `protocolo.json` | Toda la configuración: semillas, escenarios, mapas y grillas |
| `data/textos.csv` | Los 560 textos, con sus ventanas de 40, 20 y 10 caracteres |
| `results/v1/` | Resultados usados en el informe |
| `results/piloto/`, `results/piloto_grilla6/` | Pilotos que solo usan validación |

## Reproducir

```bash
uv venv --python 3.14.5 .venv
uv pip sync --python .venv/bin/python requirements.lock
.venv/bin/python preparar_datos.py                       # reconstruye data/textos.csv
.venv/bin/python ejecutar_experimento.py --salida results/v2   # ~1 minuto con 14 procesos
.venv/bin/python ejecutar_ruido.py --resultados results/v2     # ~4 minutos
.venv/bin/python generar_informe.py --resultados results/v2 --destino results/v2/informe
```

Los programas no sobrescriben una carpeta de resultados existente. Con el
entorno fijado, una nueva ejecución entrega las mismas métricas.

## Orden en que se tomaron las decisiones

1. `ejecutar_experimento.py --piloto` corre todos los largos de ventana
   candidatos y **no evalúa en prueba**.
2. Con el piloto se fijó la ventana corta en 20 caracteres: es el mayor largo
   con que el SVM RBF baja de 0,95 de F1 en validación (0,992 con 40, 0,912 con
   20 y 0,712 con 10).
3. Un segundo piloto con grillas de 6 valores mejoró el F1 de validación en
   0,011 como máximo, así que se mantuvo la grilla de 5 valores.
4. Recién entonces se fijó `protocolo.json` y se ejecutó la evaluación en prueba.

## Archivos de resultados

| Archivo | Contenido |
|---|---|
| `metricas.csv` | Por escenario, partición y modelo: hiperparámetros elegidos, F1 y exactitud |
| `ensayos.csv` | F1 de validación de las 15 combinaciones probadas por modelo |
| `diagnosticos.csv` | Similitud mediana, dentro de un idioma y entre idiomas, por valor del parámetro |
| `muestreo.csv` | QSVM B con 256, 1024 y 4096 shots |
| `ruido.csv` | QSVM B con el modelo de ruido de `FakeTorino` |
| `comprobacion_muestreo.json` | Binomial frente a circuitos ejecutados en Qiskit Aer sin ruido |
| `predicciones.csv` | Cada predicción individual de prueba |
| `preprocesamiento.csv` | N-gramas distintos, varianza explicada y textos sin n-gramas conocidos |

## Datos

FLORES-200, partición `dev`, inglés y español, licencia CC BY-SA 4.0
(<https://github.com/facebookresearch/flores>). Los primeros 150 pares son los
del Avance 1. `preparar_datos.py` lo comprueba cuando la carpeta de ese
experimento está junto a esta; como no forma parte del repositorio, al
reconstruir los datos aquí la comprobación se omite y el campo
`continuidad_con_avance_1` de `data/manifiesto.json` queda en `null`.

## Licencia

El código se distribuye bajo la licencia MIT (archivo `LICENSE`). Los archivos
de `data/` provienen de FLORES-200 y conservan su licencia CC BY-SA 4.0.
