# Laboratorio 03: ensambles y búsqueda de hiperparámetros en rostros

Comparación reproducible de **3 representaciones** (PCA, LDA, Fisherfaces) × **3 ensambles** (Random Forest, AdaBoost, Gradient Boosting) × **2 estrategias de búsqueda** (GridSearchCV y RandomizedSearchCV) sobre **Olivetti** y **LFW**: 18 búsquedas por base, 36 en total.

La pregunta de trabajo sigue siendo si una fotografía nueva corresponde a una identidad ya conocida. Cada búsqueda recibe **píxeles** y un `Pipeline(embedding, clasificador)`, de modo que el embedding se vuelve a aprender dentro de cada fold solo con las fotos de entrenamiento del fold. Así la validación cruzada no tiene fuga.

## Requisitos

- [Conda](https://docs.conda.io/) (Miniconda o Anaconda)
- Uso académico de Olivetti y LFW, con atribución a scikit-learn y a las fuentes originales de las fotografías
- Probado para correr en un i5-7300HQ (4 hilos) con 8 GB de RAM

## Entorno conda

No use `pip install` ni `requirements.txt`. El entorno oficial es `environment.yml`.

```bash
conda env create -f environment.yml
conda activate lab03-ml-2026-2
```

Para actualizarlo:

```bash
conda env update -f environment.yml --prune
```

Los valores por defecto (semilla 42, 25 % de prueba, 4 procesos, caché en `data/cache`) alcanzan para ejecutar el laboratorio. Si quiere cambiarlos:

```bash
cp .env.example .env
```

## Cómo ejecutar

Desde la raíz del repositorio, con el entorno activado:

```bash
python main.py olivetti       # 18 búsquedas sobre Olivetti
python main.py lfw            # 18 búsquedas sobre LFW (la más lenta)
python main.py experimentos   # Olivetti y después LFW
python main.py resumen        # rehace tablas y figuras sin entrenar
streamlit run app.py          # foto de TEST con el pipeline elegido
```

La primera ejecución descarga Olivetti y LFW en `data/cache/`.

### Reanudar y probar por partes

Cada búsqueda se guarda al terminar. Si interrumpe la ejecución (o se apaga el PC), al repetir el comando se **reutilizan las búsquedas ya calculadas** y solo se hacen las que faltan. Si cambia el espacio de hiperparámetros, la semilla u otro parámetro del protocolo, esa búsqueda se recalcula sola.

```bash
python main.py olivetti --embeddings pca --algoritmos rf --busquedas random   # prueba de una búsqueda
python main.py lfw --embeddings fisherfaces lda                               # solo dos representaciones
python main.py lfw --n-jobs 2                                                 # menos procesos
python main.py lfw --forzar                                                   # recalcula todo
```

### Tiempos esperables

Las búsquedas usan `n_jobs=4` (un candidato y fold por hilo). Gradient Boosting es la parte más cara, sobre todo en LFW (50 identidades × 50-100 etapas = hasta 5.000 árboles por ajuste, y Grid hace 37 ajustes por representación).

Estimación a partir de una prueba con datos sintéticos del mismo tamaño y 2 hilos (no es una medición en su equipo): Olivetti ≈ 5 min y LFW ≈ 35 min. Con 4 hilos debería ser cerca de la mitad, es decir, unos 3-5 min para Olivetti y 20-45 min para LFW. Los tiempos que se guardan en el CSV dependen de `N_JOBS`: indique el valor usado en el informe.

Mientras corre, cierre navegadores y otros programas pesados: con 8 GB de RAM el proceso cabe sin problema, pero los 4 hilos quedan ocupados.

## Protocolo

- Semilla `42` y `test_size=0.25`, con `stratify=y`, mismos índices y orden para todos los modelos.
- Representaciones fijas, aprendidas dentro de cada fold:
  - PCA: `n_components=20`, `svd_solver="full"`
  - LDA: `n_components=min(20, C-1)`, `solver="svd"`
  - Fisherfaces: `PCA(100)` → `LDA(min(20, C-1))`
- Validación: `StratifiedKFold(3, shuffle=True, random_state=42)` sobre TRAIN. Los mismos folds para las 18 búsquedas de una base.
- Puntuación: `f1_macro` (con `accuracy` registrada). `refit="f1_macro"` reajusta el mejor pipeline con todo TRAIN.
- GridSearchCV recorre las 12 combinaciones; RandomizedSearchCV muestrea 6 (`random_state=42`) del mismo espacio.
- TEST solo se usa al final, con `predict`, para medir el pipeline ya reajustado. Nunca selecciona nada.

| Ensamble | Espacio (12 combinaciones) | Fijos |
| --- | --- | --- |
| Random Forest | `n_estimators` 100, 200 · `max_depth` 10, 20, None · `min_samples_leaf` 1, 2 | `bootstrap=True`, `max_features="sqrt"`, `n_jobs=1` |
| AdaBoost | `n_estimators` 100, 200 · `learning_rate` 0.05, 0.1, 1.0 · `estimator__max_depth` 1, 2 | `DecisionTreeClassifier(random_state=42)` |
| Gradient Boosting | `n_estimators` 50, 100 · `learning_rate` 0.05, 0.1 · `max_depth` 1, 2, 3 | `loss="log_loss"`, `subsample=1.0` |

## Qué se guarda

Todo se regenera con `main.py`.

| Archivo | Contenido |
| --- | --- |
| `data/resultados/resumen_busquedas.csv` | Una fila por búsqueda (36): mejores parámetros, macro-F1 CV ± DE, macro-F1 y accuracy TEST, tiempos de búsqueda, reajuste y predicción, cantidad de candidatos |
| `data/resultados/errores_por_identidad.csv` | Aciertos y errores de TEST por identidad, con la identidad con la que más se confunde |
| `data/resultados/entorno.json` | Equipo (CPU, RAM, sistema) y versiones de las librerías |
| `data/resultados/<base>/cv_results/` | `cv_results_` completo de cada búsqueda |
| `data/resultados/<base>/confusiones/` | Matriz de confusión de TEST de cada búsqueda |
| `data/resultados/<base>/particion.json` | Índices de TRAIN, TEST y de los folds |
| `data/modelos/` | Pipeline ganador de cada búsqueda (`.joblib`) |
| `figuras/` | Grid frente a Random (calidad y tiempo), comparación Olivetti/LFW y matriz de confusión de la mejor configuración |

## Interfaz

`streamlit run app.py` permite elegir base (Olivetti o LFW), representación, ensamble y búsqueda, y una fotografía del conjunto de TEST. Muestra la identidad real y la predicha, si hubo acierto o error, y las cinco identidades más probables. El filtro de la barra lateral deja ver solo aciertos o solo errores.

La interfaz **carga el pipeline guardado y solo predice**: no reajusta nada. Si falta el archivo, muestra el comando que lo genera.

No cargue fotografías personales. Los rostros son datos biométricos.

## Estructura del repositorio

```
main.py                    Línea de comandos
app.py                     Interfaz Streamlit
environment.yml            Entorno conda
src/config.py              Constantes del protocolo (parámetros editables)
src/representaciones.py    PCA, LDA y Fisherfaces
src/ensambles.py           Random Forest, AdaBoost, Gradient Boosting y sus espacios
src/busqueda.py            Grid y Random con CV, reanudación y errores controlados
src/resultados.py          Evaluación en TEST, archivos de resultados y resumen
src/figuras.py             Figuras de comparación
src/entorno.py             Equipo y versiones
src/pipeline.py            Orquestación por base de datos
src/datos/                 Olivetti, LFW y división estratificada
src/interfaz/              Servicio de predicción sobre TEST
data/                      Caché, modelos y resultados (generados)
figuras/                   Figuras (generadas)
```

## Ética

- El análisis es académico y no justifica vigilancia ni un rendimiento en poblaciones nuevas.
- Use Olivetti y LFW respetando sus condiciones y cite las fuentes.
- No incorpore fotografías personales sin autorización ni infiera atributos sensibles.
- Un acierto en este conjunto de prueba no demuestra que el sistema reconozca a otras personas.
