# Fine-tuning de T5, FLAN-T5 y mT5 para traducción de Inglés a Pictogramas (ARASAAC)

Este notebook es una **prueba de concepto (PoC)** pensada para ejecutarse en el nivel **gratuito de Google Colab** (GPU T4, ~12-15 GB de RAM, sesiones con límite de tiempo).

## Objetivo

Convertir una oración en inglés en una secuencia de **pictogramas de ARASAAC**, usando el dataset [`licaaron/text-to-picto-dataset`](https://www.google.com/search?q=https://huggingface.co/datasets/licaaron/text-to-picto-dataset) (67,981 filas, splits `train` / `validation` / `test`).

## Estructura del dataset

| columna | descripción |
| --- | --- |
| `id` | identificador único de la fila (nombres heredados de archivos de Common Voice; **no** hay audio en este dataset, es puramente texto) |
| `src` | oración original en inglés |
| `tgt` | secuencia de "conceptos" en inglés, uno por cada pictograma (versión simplificada/lematizada de `src`) |
| `pictos` | lista de IDs de pictogramas de ARASAAC, **alineados 1 a 1, en el mismo orden, con las palabras de `tgt**` |

Ejemplo real del dataset:

```
src:    "the seat of the county is watertown"
tgt:    "the seat of be city"
pictos: [8476, 36505, 7074, 36480, 2704]

```

Nótese que `tgt` tiene 5 palabras y `pictos` tiene 5 IDs: cada palabra de `tgt` corresponde, por posición, a un pictograma. Verificaremos esta suposición en la sección de EDA.

## Enfoque de modelado: texto → concepto → pictograma

Entrenamos los modelos como **`src -> tgt`** (traducción a "texto pictografiable"), en vez de generar directamente los IDs numéricos de `pictos`. Razones:

* Los IDs de ARASAAC son arbitrarios (no guardan relación semántica entre sí), así que pedirle a un modelo de lenguaje que genere directamente números como `"8476 36505 7074"` es una tarea mucho más difícil de aprender y generaliza peor que generar palabras reales del inglés.
* Como cada palabra de `tgt` corresponde 1 a 1 (por posición) con un elemento de `pictos`, podemos construir un diccionario `palabra -> id_pictograma` a partir del propio split de entrenamiento, y usarlo para convertir determinísticamente la salida del modelo en IDs de ARASAAC.
* Este es el mismo enfoque de dos etapas ("texto → concepto → pictograma") usado en la literatura (p. ej. PictoEduca, ImageCLEFtoPicto), y es mucho más ligero de entrenar en una GPU gratuita que generar IDs directamente.

## Modelos que vamos a afinar

| modelo | familia | notas |
| --- | --- | --- |
| `t5-small` | T5 v1.0 | ~60M parámetros, preentrenado principalmente en inglés, estable en `fp16` |
| `google/flan-t5-small` | FLAN-T5 (T5 v1.1 + instrucciones) | ~80M parámetros, mejor comprensión de instrucciones en lenguaje natural |
| `google/mt5-small` | mT5 | ~300M parámetros (vocabulario multilingüe de ~250k tokens), permite extender a otros idiomas de entrada en el futuro |

> ⚠️ **Nota de licencia:** los pictogramas de ARASAAC se distribuyen bajo licencia **CC BY-NC-SA** (uso no comercial, con atribución, compartir-igual). Ten esto en cuenta si planeas ir más allá de esta PoC.

## Qué encontrarás en este notebook

1. Instalación y configuración
2. Carga y análisis exploratorio del dataset (EDA)
3. Construcción del diccionario palabra → pictograma
4. Preprocesamiento y tokenización
5. Fine-tuning de `t5-small`
6. Fine-tuning de `google/flan-t5-small`
7. Fine-tuning de `google/mt5-small`
8. Evaluación (BLEU + métricas específicas de pictogramas) y comparación de los 3 modelos
9. Inferencia cualitativa con visualización de pictogramas reales de ARASAAC
10. Guardado de modelos
11. Notas para escalar más allá de la PoC

> ⚠️ **Nota sobre Colab gratuito:** por defecto este notebook usa una **muestra reducida** del dataset (configurable) y modelos "small" para poder entrenar los tres modelos en un par de horas en una GPU T4 gratuita. Si tienes Colab Pro/Pro+, más tiempo o una GPU más potente, aumenta `train_subset_size` y `num_train_epochs` en la celda de configuración.
> Recuerda activar la GPU: **Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU (T4)**.

## Análisis Exploratorio (EDA)

* **Alineación:** Se verificó la alineación palabra-pictograma, confirmando que cada palabra en `tgt` se corresponde con un elemento en la lista `pictos` en el 100% de los casos (0 desajustes en las 59,278 filas de entrenamiento).
* **Distribución de Longitudes:**
* La longitud media de las oraciones originales en inglés (`src`) es de 8.0 palabras, con un máximo de 20.
* Las secuencias objetivo (`tgt`) y de pictogramas (`pictos`) tienen una longitud media idéntica de 6.4 (lo que es coherente con la correspondencia 1 a 1), alcanzando un máximo de 8.


* **Vocabulario:**
* El conjunto de entrenamiento cuenta con un vocabulario de conceptos (`tgt`) de 6,715 palabras únicas.
* Existen 5,429 IDs de pictogramas únicos.


* **Polisemia (Diccionario):** Al construir el diccionario que mapea palabras a pictogramas tomando el emparejamiento más frecuente en el conjunto de entrenamiento, se encontró que 1,252 palabras (el 18.6% del vocabulario) están asociadas a más de un ID de pictograma posible en los datos. Esto subraya la polisemia de ciertas palabras (ej. "the", "seat", "be", "city", "he").

## Resultados de Fine-tuning

Se ajustaron los tres modelos (`t5-small`, `google/flan-t5-small` y `google/mt5-small`) en una submuestra de 8000 ejemplos de entrenamiento, y se evaluaron en un conjunto de prueba de 1000 ejemplos. Los modelos se entrenaron por 3 épocas.

Las tablas de progreso durante el entrenamiento evidencian una mejora continua:

* **`t5-small`:** Logró una puntuación BLEU de 24.53 y un Exact Match de texto de 4.20 en la época 3.
* **`google/flan-t5-small`:** Consiguió un BLEU de 26.60 y un Exact Match de texto de 4.70 en la época 3.
* **`google/mt5-small`:** Mostró el mejor desempeño en estas métricas durante el entrenamiento, con un BLEU de 27.67 y un Exact Match de texto de 4.10 en la época 3.

**Evaluación a nivel de pictograma en el Test Set:**

A pesar del progreso observado en las métricas basadas en texto (como BLEU) durante el entrenamiento, los resultados a nivel de pictograma, obtenidos al mapear las palabras generadas a los correspondientes IDs de pictogramas usando el diccionario, resultaron ser consistentemente bajos para los tres modelos, arrojando valores cercanos a 0 en las métricas de coincidencia exacta y valores de 0.1 en las medidas de precisión, sensibilidad (recall) y F1-score a nivel de pictograma.

| Modelo | Exact Match (Pictogramas) | Precisión (Pictos) | Recall (Pictos) | F1 (Pictos) |
| --- | --- | --- | --- | --- |
| t5-small | 0.0 | 0.1 | 0.1 | 0.1 |
| flan-t5-small | 0.0 | 0.1 | 0.1 | 0.1 |
| mt5-small | 0.0 | 0.1 | 0.1 | 0.1 |

*Análisis de predicciones:* Revisando ejemplos de salidas del modelo `flan-t5-small`, se constata que las traducciones, aunque en ocasiones próximas desde el punto de vista léxico o conceptual al inglés original (ej. "she meeting in the metropolis" frente a la frase original "she meets in the cave cueva del guayabo"), difieren considerablemente de la secuencia de conceptos esperada (y, por consiguiente, en la de IDs).

## Conclusiones Preliminares y Escalado

Estos resultados sugieren que, si bien los modelos aprenden a generar texto estructuralmente parecido, la conversión a los conceptos pictográficos exactos mediante este diccionario básico resulta poco eficaz o la métrica de correspondencia estricta es demasiado exigente, dada la posible multiplicidad de sinónimos y aproximaciones posibles.

Para una iteración más avanzada del proyecto, se recomienda:

* Aumentar significativamente el tamaño del conjunto de datos de entrenamiento.
* Contemplar un proceso de desambiguación (WSD) o un sistema más avanzado para transformar las palabras en los IDs precisos, mitigando los inconvenientes producidos por la polisemia.
* Emplear arquitecturas de mayor envergadura y prolongar el número de épocas de ajuste.
* Incorporar estrategias de búsqueda con restricciones (constrained beam search) durante la etapa de generación.
