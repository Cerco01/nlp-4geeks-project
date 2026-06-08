# Clasificador de URLs spam con NLP y SVM

## Contexto

En este proyecto he construido un sistema capaz de detectar si una URL corresponde a spam o no spam.

El objetivo del ejercicio es aplicar técnicas básicas de `NLP` sobre URLs, convertir el texto en variables numéricas y entrenar un modelo de clasificación con `SVM`.

El proyecto parte del ejercicio original de [4Geeks Academy](https://github.com/4GeeksAcademy), disponible en el repositorio [NLP Project Tutorial](https://github.com/4GeeksAcademy/NLP-project-tutorial).

## Dataset

El dataset utilizado contiene URLs etiquetadas con una variable booleana que indica si la URL es spam.

Fuente del dataset:

```text
https://raw.githubusercontent.com/4GeeksAcademy/NLP-project-tutorial/main/url_spam.csv
```

Columnas principales:

| Variable | Descripción | Tipo |
| --- | --- | --- |
| `url` | Dirección web analizada por el modelo | Texto |
| `is_spam` | Variable objetivo: `True` si la URL es spam, `False` si no lo es | Booleano |

El dataset local se guarda en `data/raw/`, pero no se sube al repositorio.

## Qué incluye el proyecto

- Carga y revisión inicial del dataset.
- Análisis de la variable objetivo `is_spam`.
- Preprocesamiento básico de URLs.
- Separación en conjuntos de entrenamiento y prueba.
- Vectorización del texto con `TF-IDF`.
- Entrenamiento de un modelo base con `SVM`.
- Evaluación con `accuracy`, `precision`, `recall`, `f1-score` y matriz de confusión.
- Optimización del pipeline completo con `GridSearchCV`.
- Comparación entre modelo base y modelo optimizado.
- Guardado del modelo final en `models/`.

## Técnicas utilizadas

### NLP sobre URLs

Las URLs se tratan como texto. Para que el modelo pueda aprender patrones, primero se transforman en una representación numérica.

En este proyecto se usa `TF-IDF`, que asigna peso a los términos según su frecuencia dentro de cada URL y su importancia relativa dentro del conjunto completo.

### Pipeline de Machine Learning

El modelo se entrena dentro de un `Pipeline` de `scikit-learn`. Esto permite encadenar la vectorización y el clasificador en un único flujo:

```text
URL cruda -> TF-IDF -> SVM -> predicción
```

Guardar el pipeline completo es importante porque conserva la misma transformación usada durante el entrenamiento.

### SVM

Se utiliza `SVC` como clasificador principal. Este modelo busca una frontera de decisión que separe las URLs spam de las no spam.

En este caso, el mejor resultado se obtuvo con un kernel lineal, una configuración habitual cuando se trabaja con texto vectorizado mediante `TF-IDF`.

### Optimización con GridSearchCV

Después del modelo base, se utiliza `GridSearchCV` para probar varias combinaciones de hiperparámetros del vectorizador y del clasificador.

La métrica principal usada para optimizar es `f1`, porque la variable objetivo está desbalanceada y no conviene decidir solo con `accuracy`.

## Resultados

El modelo base ya obtuvo un rendimiento sólido:

| Modelo | Accuracy | F1 spam |
| --- | ---: | ---: |
| Base | 0.9383 | 0.8674 |
| Optimizado | 0.9567 | 0.9065 |

El mejor modelo encontrado por `GridSearchCV` usa:

| Hiperparámetro | Valor |
| --- | --- |
| `svm__C` | `10` |
| `svm__kernel` | `linear` |
| `tfidf__min_df` | `2` |
| `tfidf__ngram_range` | `(1, 1)` |

La matriz de confusión del modelo optimizado muestra:

| Valor real / Predicción | False | True |
| --- | ---: | ---: |
| False | 448 | 13 |
| True | 13 | 126 |

El modelo optimizado mejora la detección de URLs spam sin empeorar el rendimiento general.

## Modelo final

El modelo final se guarda en:

```text
models/svm_url_spam_classifier.joblib
```

Este archivo contiene el pipeline completo, por lo que puede recibir URLs crudas y generar predicciones directamente.

## Archivos principales

- `src/explore.ipynb`: notebook principal con el análisis, entrenamiento, evaluación y conclusiones.
- `src/apple.mplstyle`: estilo visual usado en las gráficas.
- `requirements.txt`: dependencias necesarias para ejecutar el proyecto.
- `models/svm_url_spam_classifier.joblib`: pipeline final entrenado.
- `data/raw/`: carpeta local para guardar el dataset original. No se sube al repositorio.

## Cómo usar este proyecto

1. Clonar el repositorio.
2. Instalar las dependencias.

```bash
pip install -r requirements.txt
```

3. Descargar el dataset desde la fuente indicada y guardarlo en `data/raw/url_spam.csv`.
4. Abrir y ejecutar el notebook principal.

```text
src/explore.ipynb
```

5. Al final del notebook se genera el modelo entrenado en `models/`.

## Requisitos

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
joblib
```

## Limitaciones

El modelo aprende patrones presentes en este dataset. Si aparecen URLs con estructuras muy diferentes, abreviadores nuevos o técnicas de spam más modernas, sería necesario reentrenarlo con datos actualizados.

## Créditos

Este proyecto fue realizado como parte del [Bootcamp de Data Science y Machine Learning de 4Geeks](https://4geeksacademy.com/en/career-programs/data-science-ml).

El enunciado original pertenece a [4Geeks Academy](https://github.com/4GeeksAcademy).
