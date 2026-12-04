# Sistema inteligente de diagnóstico automotriz

Prototipo académico que compara dos enfoques de aprendizaje sobre un mismo
problema de diagnóstico de averías:

1. **Aprendizaje supervisado** con Random Forest.
2. **Aprendizaje por reforzamiento** con Q-Learning tabular y tabla Q dispersa.

> **Estado actual: ETAPA 7 finalizada.** Random Forest y Q-Learning están
> implementados, entrenados y evaluados con las particiones oficiales. La
> comparación se consolidó con un protocolo común de una predicción por modelo
> y caso sobre los mismos 225 registros de test; los diez escenarios de
> Q-Learning se analizan por separado como estudio de robustez. La ETAPA 7
> reevaluó los artefactos guardados **sin reentrenarlos**, documentó la
> procedencia sintética del dataset y publicó el informe en
> `docs/evaluacion_experimental.md`. La aplicación Streamlit permite introducir
> síntomas, elegir una de las dos modalidades, recibir **un único
> prediagnóstico** y registrar la comprobación del mecánico solo en la sesión
> actual. El agente Q-Learning pregunta por síntomas observables; no realiza
> pruebas mecánicas ni aprende durante el uso. La suite final tiene
> **210 pruebas superadas**.

---

## 1. Problema y objetivos

El sistema recibe los síntomas observados en un vehículo y estima una posible
avería entre 15 clases. Es un prototipo académico: **no sustituye una
inspección mecánica ni constituye un diagnóstico profesional**.

Objetivo general:

- Comparar Random Forest y Q-Learning sobre el mismo dataset, las mismas
  clases y exactamente los mismos casos de evaluación.

Objetivos específicos de la ETAPA 2:

- Conservar intactos los archivos originales.
- Organizar el proyecto y copiar el dataset y los catálogos a `data/raw`.
- Crear un manifiesto de integridad con hashes SHA-256, esquema, clases,
  síntomas y distribución de particiones.
- Implementar carga, validación y preprocesamiento estrictos.
- Impedir que `case_id`, `split` y `data_origin` se usen como características.
- Documentar la representación compacta del estado de Q-Learning.

Objetivos específicos de la ETAPA 3:

- Crear `.venv` e instalar las dependencias sin cambiar la versión de Python.
- Implementar Random Forest con las 30 variables binarias originales.
- Seleccionar hiperparámetros usando exclusivamente `train` y `validation`.
- Evaluar una sola vez sobre los 225 casos de `test`.
- Comparar contra un baseline `DummyClassifier`.
- Cuantificar el efecto de los patrones de síntomas repetidos entre `train` y
  `test` mediante un análisis de sensibilidad.
- Guardar modelo, metadatos, métricas, predicciones y gráficos.

Objetivos específicos de la ETAPA 4:

- Simular la interacción con un cliente mediante preguntas sobre los 30
  síntomas, sin exigir mediciones ni comprobaciones técnicas.
- Representar el estado con `known_mask` y `positive_mask` para distinguir
  síntoma desconocido, presente y ausente.
- Implementar Q-Learning tabular con tabla Q dispersa y política ε-greedy.
- Entrenar exclusivamente con los 1.050 casos de train.
- Evaluar la política en validation y, una sola vez, en test con 10 escenarios
  iniciales reproducibles por registro.
- Guardar y cargar el agente sin reentrenarlo.
- Comparar resultados con Random Forest sin reducir la comparación a Accuracy.

Objetivos específicos de la ETAPA 5:

- Auditar las predicciones guardadas de las etapas 3 y 4 sin reentrenar ni
  modificar modelos, datos ni particiones.
- Verificar que ambos modelos evaluaron los mismos 225 casos de test, en el
  mismo orden y con las mismas etiquetas.
- Definir un protocolo común: 225 predicciones de Random Forest frente a las
  225 predicciones del escenario 0 de Q-Learning.
- Calcular métricas globales, por clase y matrices de confusión equivalentes.
- Analizar los 2.250 episodios completos como evaluación complementaria de
  robustez, no como casos independientes ni como selección de escenario.
- Generar tablas, gráficos, pruebas automatizadas e informe técnico en
  `reports/comparison/`.

Objetivos específicos de la ETAPA 7:

- Reevaluar los modelos ya guardados sin entrenamiento, ajuste ni escritura
  sobre datos, modelos o resultados de etapas anteriores.
- Verificar que ambos métodos usan exactamente los mismos 225 casos de `test`
  y que ningún metadato ni etiqueta se emplea como característica.
- Evaluar a Q-Learning con el entorno interactivo de inferencia, política
  greedy (ε = 0), máximo 10 preguntas y sin acceso a la etiqueta durante la
  decisión.
- Comparar clasificación directa y decisión secuencial, incluyendo información
  parcial, preguntas, recompensas y tiempo de inferencia.
- Producir `docs/justificacion_dataset_sintetico.md`,
  `docs/evaluacion_experimental.md`, artefactos nuevos en `reports/stage7/` y
  pruebas automatizadas del protocolo.

---

## 2. Tecnologías

- Python 3.14.8 (versión instalada; no se cambió automáticamente).
- Pandas 3.1.1.
- NumPy 2.5.4.
- Scikit-learn 1.9.1.
- Matplotlib 3.11.2 y Seaborn 0.13.2.
- Streamlit 1.67.0.
- Pytest 9.2.0.

La compatibilidad de las dependencias se comprobó con la versión de Python
instalada. `scikit-learn` y `matplotlib` disponen de ruedas `cp314` para
Windows; `pandas`, `numpy`, `seaborn`, `streamlit` y `pytest` también son
compatibles. Las versiones están fijadas en `requirements.txt`.

---

## 3. Estructura del proyecto

```text
diagnostico_automotriz/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .gitignore
│
├── docs/                          # documentación metodológica de la ETAPA 7
│   ├── justificacion_dataset_sintetico.md
│   └── evaluacion_experimental.md
│
├── data/
│   ├── raw/
│   │   ├── dataset_diagnostico_1500.csv
│   │   ├── catalogo_averias.csv
│   │   └── catalogo_sintomas.csv
│   ├── processed/                 # reservado para artefactos derivados
│   └── metadata/
│       └── manifest_integridad.json
│
├── models/
│   ├── random_forest/
│   │   ├── random_forest.joblib  # modelo final guardado
│   │   └── metadata.json         # features, clases, parámetros y métricas
│   └── q_learning/
│       ├── agent.json            # tabla Q, hiperparámetros y contrato
│       ├── metadata.json         # entrenamiento, particiones y resultados
│       └── hyperparameters.json  # configuración reproducibles
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── catalogs.py
│   │   ├── loader.py
│   │   ├── validator.py
│   │   ├── preprocessing.py
│   │   └── manifest.py
│   ├── supervised/
│   │   ├── __init__.py
│   │   └── random_forest.py      # crear, entrenar, predecir, guardar, cargar
│   ├── reinforcement/
│   │   ├── __init__.py
│   │   ├── state_encoder.py      # diseño histórico de la ETAPA 2 (no se usa al entrenar)
│   │   ├── environment.py        # máscaras, acciones, recompensas y simulación
│   │   ├── q_learning.py         # tabla Q dispersa, ε-greedy y persistencia
│   │   ├── training.py           # bucle de episodios con train
│   │   └── evaluation.py         # métricas, gráficos y experimento completo
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py            # métricas y gráficos
│   │   ├── random_forest_experiment.py
│   │   ├── comparison.py         # protocolo común de la ETAPA 5
│   │   ├── stage7_common.py      # carga solo lectura, hashes y contrato
│   │   ├── stage7_random_forest.py
│   │   ├── stage7_q_learning.py
│   │   └── stage7_comparison.py  # orquestación e informe de la ETAPA 7
│   └── interface/                # ETAPA 6: aplicación Streamlit
│       ├── app.py                # entrada: streamlit run src/interface/app.py
│       ├── pages/                # inicio, diagnóstico, resultado, evaluación, información
│       ├── components/           # formulario, panel de preguntas, resultado
│       └── services/             # integración con modelos y estado de sesión
│
├── tests/
│   ├── conftest.py
│   ├── test_loader.py
│   ├── test_validator.py
│   ├── test_anchor_mapping.py
│   ├── test_preprocessing.py
│   ├── test_state_encoder.py
│   ├── test_manifest.py
│   ├── test_original_files.py
│   ├── test_random_forest.py
│   ├── test_metrics.py
│   ├── test_random_forest_experiment.py
│   ├── test_environment.py
│   ├── test_q_learning.py
│   ├── test_training.py
│   ├── test_reinforcement_evaluation.py
│   ├── test_comparison_protocol.py
│   ├── test_stage7_experiments.py # evaluación de la ETAPA 7
│   ├── test_interface_services.py
│   └── test_interface_app.py    # AppTest, sin navegador
│
└── reports/
    ├── random_forest_metrics.json
    ├── random_forest_hyperparameters.csv
    ├── random_forest_feature_importance.csv
    ├── random_forest_test_predictions.csv
    ├── random_forest_test_unseen_predictions.csv
    ├── random_forest_validation.png
    ├── random_forest_confusion_test.png
    ├── random_forest_confusion_baseline.png
    ├── random_forest_confusion_unseen.png
    ├── random_forest_feature_importance.png
    ├── random_forest_class_f1_test.png
    ├── random_forest_metrics_comparison.png
    ├── q_learning_metrics.json
    ├── q_learning_training_history.csv
    ├── q_learning_test_predictions.csv
    ├── q_learning_validation_predictions.csv
    ├── q_learning_questions_behavior.csv
    ├── q_learning_training_reward.png
    ├── q_learning_training_epsilon.png
    ├── q_learning_training_questions.png
    ├── q_learning_validation_test.png
    ├── q_learning_validation_test_operations.png
    ├── q_learning_comparison_random_forest.png
    ├── q_learning_questions_behavior.png
    ├── q_learning_confusion_test.png
    ├── comparison/               # artefactos nuevos de la ETAPA 5
        ├── metrics_summary.json
        ├── primary_predictions.csv
        ├── per_class_metrics.csv
        ├── confusion_random_forest.csv
        ├── confusion_q_learning.csv
        ├── scenario_metrics.csv
        ├── question_distribution.csv
        ├── stability_by_case.csv
        ├── informe_etapa_5.md
        ├── metrics_comparison.png
        ├── confusion_random_forest.png
        ├── confusion_q_learning.png
        ├── q_learning_scenario_accuracy.png
        ├── q_learning_question_distribution.png
        └── per_class_f1_comparison.png

    └── stage7/                   # artefactos nuevos de la ETAPA 7
        ├── rf_results.json
        ├── rf_predictions.csv
        ├── rf_per_class_metrics.csv
        ├── rf_confusion_matrix.csv / .png
        ├── rf_pattern_analysis.csv
        ├── rf_partial_information.csv
        ├── ql_results.json
        ├── ql_episodes_*.csv
        ├── ql_per_class_*.csv
        ├── ql_questions_*.csv
        ├── comparison_results.json
        ├── comparison_table.csv
        ├── comparison_per_class.csv
        ├── comparison_questions.csv
        ├── metrics_comparison.png
        ├── confusion_random_forest.png
        ├── confusion_q_learning.png
        ├── question_distribution.png
        └── per_class_f1_comparison.png
```

Los archivos originales del dataset y de los catálogos permanecen en la raíz
del proyecto sin modificaciones. Las copias de trabajo están en `data/raw`.
El manifiesto registra los hashes de ambos grupos y comprueba que coincidan.

---

## 4. Dataset y procedencia

- **1.500 registros sintéticos.**
- **15 clases de averías**, 100 registros por clase.
- **30 variables binarias de síntomas** (`s01_a` … `s15_b`).
- Partición estratificada: **1.050 train / 225 validation / 225 test**
  (70/15/15 por clase).
- Semilla de generación: **20261122**.
- `data_origin = synthetic` en todos los registros.
- Variable objetivo: `diagnosis`.

Los nombres de las clases y los síntomas originales provienen del conjunto
*Automotive Faults Dataset for Diagnostic and Maintenance Systems*, publicado
en Zenodo con DOI [10.5281/zenodo.15626055](https://doi.org/10.5281/zenodo.15626055).
Los textos en español de `catalogo_sintomas.csv` son etiquetas de interfaz.

**El dataset no contiene diagnósticos reales.** Fue generado con reglas
heurísticas: dos síntomas ancla por clase y ruido independiente. No representa
frecuencias de taller ni probabilidades clínicas.

### 4.1. Archivos y hashes

El manifiesto `data/metadata/manifest_integridad.json` contiene:

- SHA-256 y tamaño de los originales y de las copias en `data/raw`.
- Esquema completo: columna, rol, tipo, nulabilidad y valores permitidos.
- Las 15 clases con sus conteos por partición.
- Los 30 síntomas con su clase, sistema y nombre original.
- El mapeo explícito de anclas.
- La distribución de particiones.
- Estadísticas de calidad (patrones duplicados, cruces entre splits).
- El resumen de dimensión del estado de Q-Learning.

Para reconstruirlo o verificarlo:

```bash
python -m src.data.manifest
python -m src.data.manifest --check
```

La reconstrucción no modifica los CSV; solo escribe el JSON de metadatos.

---

## 5. Contrato de datos

### 5.1. Columnas

| Columna | Rol | Regla |
|---|---|---|
| `case_id` | identificador | Único; formato `CASE-XX-NNN`; nunca es feature |
| `split` | partición | `train`, `validation` o `test`; nunca es feature |
| `s01_a` … `s15_b` | características | 30 columnas enteras, solo 0/1 |
| `diagnosis` | objetivo | 15 clases del catálogo |
| `data_origin` | metadato | Siempre `synthetic`; nunca es feature |

`METADATA_COLUMNS` y `PROTECTED_COLUMNS` viven en `src/data/catalogs.py`.
`assert_feature_columns_safe()` lanza un error si alguien intenta pasar
`case_id`, `split`, `diagnosis` o `data_origin` como característica, o si la
lista no tiene exactamente 30 nombres `sNN_x`.

### 5.2. Mapeo explícito de anclas

`build_anchor_mapping()` no usa la posición de las filas. Para cada avería:

1. Lee `symptom_1_original` y `symptom_2_original` del catálogo de averías.
2. Busca en el catálogo de síntomas las filas que coinciden en
   `fault_class` y `symptom_original_zenodo`.
3. Exige exactamente una coincidencia por ancla.
4. Verifica que cada una de las 30 variables pertenezca a una sola clase.

Así, reordenar cualquiera de los catálogos no cambia el mapeo. La prueba
`test_anchor_mapping.py` lo comprueba explícitamente.

### 5.3. Particiones

`split_dataset()` usa la columna `split` existente. No recalcula la partición,
no remuestrea y no permite identificadores compartidos entre train, validation
y test. `prepare_supervised_data()` valida el dataset completo antes de
devolver las tres matrices.

---

## 6. Módulos implementados

### 6.1. `src/data/loader.py`

- `ProjectPaths`: rutas canónicas (`data/raw`, `data/metadata`, etc.).
- `read_csv()`: lectura UTF-8 con BOM, solo lectura.
- `load_raw_dataset()`, `load_catalog_frames()`, `load_catalogs()`.
- `load_bundle()`: devuelve dataset + catálogos en `DatasetBundle`.

### 6.2. `src/data/validator.py`

`validate_dataset()` comprueba:

- Esquema exacto y orden de columnas.
- Tipos de datos: features enteras; metadatos textuales.
- 30 características binarias.
- 15 clases y 100 casos por clase.
- Ausencia de nulos.
- `case_id` único y con formato correcto.
- Valores permitidos de `split`.
- Conteos exactos por split y por clase dentro de cada split.
- Ausencia de identificadores compartidos entre particiones.
- `data_origin = synthetic`.
- Cobertura y disjunción de las anclas.
- Protección contra metadatos usados como features.

También genera **advertencias** (no errores) por:

- Patrones de síntomas repetidos.
- Patrones que cruzan particiones.
- Patrones con etiquetas conflictivas.
- `case_id` que codifica la clase.

`ValidationReport` acumula errores y advertencias. `raise_if_errors()` lanza
`DatasetValidationError` con el detalle.

`validate_manifest()` comprueba hashes, tamaños, esquema, clases, síntomas,
anclas, particiones y la declaración del estado de Q-Learning.

### 6.3. `src/data/preprocessing.py`

- `extract_features()`: devuelve solo las 30 features, en copia.
- `split_dataset()`: separa por la columna `split` y verifica solapamientos.
- `prepare_supervised_data()`: devuelve `SupervisedData` con
  `X_train`, `y_train`, `X_validation`, `y_validation`, `X_test`, `y_test`.
- `encode_binary_vector()` / `decode_binary_vector()`: máscara binaria de 30
  bits del diseño histórico; la ETAPA 4 usa directamente máscaras en
  `environment.py`.
- `binary_state_space_size()`: `2^30`.

### 6.4. `src/reinforcement/state_encoder.py`

Diseño histórico de la ETAPA 2; **no entrena ni actualiza Q** y no se usa en la
ETAPA 4. Se conserva intacto junto con el manifiesto y sus pruebas.

- `SYMPTOM_STATE_SPACE_SIZE = 2^30 = 1.073.741.824`.
- `canonical_test_history()`: valida y ordena las pruebas.
- `DiagnosticState`: `(symptom_code, test_history)`.
- `state_space_summary()`: dimensión y consecuencias.
- `MAX_TESTS_PER_EPISODE = 3`.
- `N_ACTIONS = 30` (15 pruebas + 15 diagnósticos).

### 6.5. Módulos de la ETAPA 4

- `environment.py`: `known_mask`/`positive_mask`, 30 preguntas + 15
  diagnósticos, recompensas, límite de preguntas y simulación del episodio.
- `q_learning.py`: tabla Q dispersa, ε-greedy, actualización Q y persistencia.
- `training.py`: episodios con casos de train e historial de entrenamiento.
- `evaluation.py`: evaluación greedy, métricas, patrones vistos/no vistos,
  gráficos y ejecución completa del experimento.

### 6.6. `src/evaluation/comparison.py` (ETAPA 5)

Reutiliza las predicciones guardadas, verifica la correspondencia de casos,
aplica el protocolo común de una predicción por modelo y caso, genera métricas,
tablas, gráficos y el informe técnico en `reports/comparison/`. Lee los modelos
guardados para comprobar la reproducibilidad del escenario 0; no entrena ni
escribe sobre los artefactos de las etapas anteriores.

### 6.7. Módulos de la ETAPA 7

- `stage7_common.py`: carga de artefactos en solo lectura, validación del
  contrato, semillas y hashes de 23 archivos protegidos.
- `stage7_random_forest.py`: reevaluación del modelo guardado, métricas,
  per-class, confusiones, patrones e información parcial.
- `stage7_q_learning.py`: evaluación del agente guardado con el entorno
  interactivo, dos protocolos de información inicial y análisis de preguntas.
- `stage7_comparison.py`: orquestación, tabla comparativa, gráficos, CSV/JSON e
  informe `docs/evaluacion_experimental.md`.

Ninguno de estos módulos entrena modelos ni sobrescribe los resultados de las
etapas anteriores.

---

## 7. Random Forest (ETAPA 3)

### 7.1. Fundamentos

Un Random Forest es un conjunto de árboles de decisión entrenados sobre
remuestreos bootstrap de los datos. En cada división de un árbol se considera
un subconjunto aleatorio de variables. La predicción final es el voto
mayoritario de los árboles y la probabilidad estimada es la proporción de
votos por clase.

Esto reduce la varianza respecto a un árbol único, pero **no elimina el sesgo
del dataset sintético**. El modelo aprende patrones presentes en los datos; no
descubre relaciones mecánicas reales.

### 7.2. Entradas y salidas

- Entrada: exactamente las 30 variables binarias `s01_a` … `s15_b`.
- Objetivo: `diagnosis` (15 clases).
- Nunca entran como features: `case_id`, `split`, `data_origin` ni `diagnosis`.
- Salidas: clase predicha, probabilidades por clase e importancias.
- Semilla: `random_state = 42` en todos los ajustes y en el baseline.

`src/supervised/random_forest.py` expone funciones independientes:

| Función | Responsabilidad |
|---|---|
| `create_random_forest()` | Crear el estimador con hiperparámetros y semilla |
| `train_random_forest()` | Validar la matriz y entrenar con train |
| `predict()` | Predecir la clase comprobando nombres y orden de features |
| `predict_proba()` / `get_class_probabilities()` | Probabilidades por clase |
| `get_class_scores()` | Puntuaciones por clase; en RF son probabilidades |
| `get_feature_importances()` | Importancias ordenadas de las 30 variables |
| `tune_random_forest()` | Comparar configuraciones con train + validation |
| `save_model()` / `load_model()` | Persistir y recuperar modelo, features y clases |
| `save_metadata()` / `load_metadata()` | Persistir y recuperar metadatos JSON |

El modelo guarda `feature_names_in_`. En inferencia, un DataFrame con columnas
reordenadas, ausentes o extrañas se rechaza explícitamente. Así se evita el
error silencioso de diagnosticar con el síntoma equivocado.

### 7.3. Selección de hiperparámetros

Se evaluaron cinco configuraciones razonables. El criterio principal fue
**F1 macro en validation**; Accuracy se usó solo como desempate. Test no intervino
en esta decisión.

| ID | `n_estimators` | `max_depth` | `min_samples_leaf` | `max_features` | Accuracy val. | F1 macro val. |
|---|---:|---:|---:|---|---:|---:|
| C1 | 300 | `None` | 1 | `sqrt` | 0,9022 | 0,9012 |
| C2 | 500 | `None` | 1 | `sqrt` | 0,9022 | 0,9003 |
| C3 | 300 | 12 | 1 | `sqrt` | 0,8978 | 0,8961 |
| **C4 (seleccionada)** | **300** | **`None`** | **2** | **`sqrt`** | **0,9111** | **0,9107** |
| C5 | 300 | `None` | 1 | 0,5 | 0,8933 | 0,8927 |

Parámetros fijos restantes: `criterion="gini"`, `bootstrap=True`,
`random_state=42`, `n_jobs=-1`.

### 7.4. Evaluación final en test

Evaluación única sobre los 225 registros de `test`, después de fijar C4:

| Métrica | Valor |
|---|---:|
| Accuracy | 0,8933 |
| Precision macro | 0,9014 |
| Recall macro | 0,8933 |
| F1 macro | 0,8933 |

El modelo predijo las 15 clases. La matriz de confusión completa, el reporte
por clase y las 225 predicciones están en `reports/random_forest_metrics.json`
y `reports/random_forest_test_predictions.csv`.

Las clases con menor F1 en test fueron PCV Valve (0,759), Heater Core (0,788),
Brake Caliper (0,815) y Wiper Motor (0,839). Las más estables incluyen Water
Pump y Wheel Bearing (0,966), AC Compressor (1,000), Catalytic Converter y Fuel
Filter (0,933).

### 7.5. Baseline

Se entrenó `DummyClassifier(strategy="most_frequent", random_state=42)` con
`train` y se evaluó sobre el mismo test:

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| DummyClassifier | 0,0667 | 0,0044 | 0,0667 | 0,0083 |
| Random Forest | 0,8933 | 0,9014 | 0,8933 | 0,8933 |

La mejora en Accuracy es de 0,8267 (82,67 puntos porcentuales). El baseline
sirve para demostrar que existe aprendizaje útil, no para establecer un
rendimiento clínico de referencia.

### 7.6. Análisis de sensibilidad: patrones no vistos

La auditoría de ETAPA 1 encontró patrones de síntomas idénticos repetidos en
distintas particiones. Se marcaron los casos de test cuyo vector de 30 síntomas
no aparece en train:

| Subconjunto | Casos | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|---:|
| Test completo | 225 | 0,8933 | 0,9014 | 0,8933 | 0,8933 |
| Test con patrón visto en train | 135 | 0,9481 | 0,9517 | 0,9476 | 0,9462 |
| **Test sin patrón visto en train** | **90** | **0,8111** | **0,8398** | **0,8051** | **0,8060** |

El 60 % de test tiene un patrón exacto en train. La diferencia de Accuracy entre
patrones vistos y no vistos es de 13,70 puntos porcentuales; en F1 macro es de
14,02 puntos. Por tanto, el resultado del test completo es optimista como
estimación de generalización. No se eliminaron filas: solo se estratificó la
evaluación para hacer visible el problema.

### 7.7. Importancia de características

Importancias del modelo, ordenadas. **No son explicaciones causales ni
evidencia clínica**; solo indican cuánto contribuyó cada variable a reducir la
impureza en los bosques entrenados.

| # | Variable | Síntoma (catálogo) | Importancia |
|---:|---|---|---:|
| 1 | `s11_a` | El motor se apaga a altas velocidades | 0,0529 |
| 2 | `s06_a` | Vibración de la transmisión | 0,0508 |
| 3 | `s09_a` | Olor a huevos podridos en el escape | 0,0445 |
| 4 | `s05_a` | El motor se sobrecalienta | 0,0432 |
| 5 | `s10_a` | El motor presenta fallos de encendido | 0,0423 |
| 6 | `s12_a` | Fugas de aceite | 0,0410 |
| 7 | `s08_a` | Los limpiaparabrisas no funcionan | 0,0407 |
| 8 | `s07_a` | El motor no gira al intentar arrancar | 0,0391 |
| 9 | `s02_a` | El vehículo se desvía hacia un lado al frenar | 0,0375 |
| 10 | `s02_b` | Freno rozando o quedándose frenado | 0,0375 |

Las 30 importancias están en `reports/random_forest_feature_importance.csv` y
en `reports/random_forest_feature_importance.png`.

### 7.8. Artefactos generados

- Modelo: `models/random_forest/random_forest.joblib`.
- Metadatos: `models/random_forest/metadata.json`.
- Métricas completas: `reports/random_forest_metrics.json`.
- Candidatos: `reports/random_forest_hyperparameters.csv`.
- Importancias: `reports/random_forest_feature_importance.csv`.
- Predicciones de test: `reports/random_forest_test_predictions.csv`.
- Predicciones no vistas: `reports/random_forest_test_unseen_predictions.csv`.
- Gráficos: `random_forest_validation.png`,
  `random_forest_confusion_test.png`, `random_forest_confusion_baseline.png`,
  `random_forest_confusion_unseen.png`,
  `random_forest_feature_importance.png`,
  `random_forest_class_f1_test.png` y
  `random_forest_metrics_comparison.png`.

Para repetir la ejecución completa:

```bash
.venv\Scripts\python.exe -m src.evaluation.random_forest_experiment
```

La ejecución usa el dataset de `data/raw` y no modifica los archivos
originales.

### 7.9. Métricas implementadas

`src/evaluation/metrics.py` calcula:

- Accuracy.
- Precision macro.
- Recall macro.
- F1 macro.
- Classification report por clase.
- Matriz de confusión.

Se usan promedios macro porque interesan las 15 clases por igual. Los gráficos
se generan con Matplotlib y Seaborn, usando el backend `Agg` para que funcionen
sin pantalla.

---

## 8. Q-Learning: preguntas sobre síntomas y tabla dispersa

### 8.1. Cambio metodológico documentado

La ETAPA 2 conservó un diseño histórico: una máscara de 30 bits, 15 pruebas
diagnósticas, máximo tres pruebas y recompensa de −0,5 por prueba. Ese diseño
sigue intacto en `src/reinforcement/state_encoder.py`, en el manifiesto de
integridad y en sus pruebas, pero **no se usa para entrenar**.

La ETAPA 4 lo sustituye por un agente que pregunta al cliente por síntomas
observables. El cambio se autorizó explícitamente para respetar la
especificación de la etapa sin alterar resultados de etapas anteriores.

### 8.2. Fundamento

El aprendizaje por refuerzo trata de un agente que toma decisiones
secuenciales, observa el estado resultante y recibe una recompensa. Q-Learning
estima el valor de cada acción en cada estado:

```text
Q(s,a) ← Q(s,a) + α [r + γ·max Q(s',a') − Q(s,a)]
```

En estados terminales el valor futuro es cero. La tabla es un **diccionario
disperso**: solo se guardan los pares estado-acción visitados.

### 8.3. Estado y observación

El bit `i` corresponde a `feature_names[i]` (orden determinista de los 30
síntomas). El agente recibe dos máscaras:

| Situación del síntoma | `known_mask` | `positive_mask` |
|---|---:|---:|
| Desconocido (no preguntado aún) | 0 | 0 |
| Confirmado presente | 1 | 1 |
| Confirmado ausente | 1 | 0 |

`positive_mask` siempre es subconjunto de `known_mask`. La clave tabular es
`(known_mask, positive_mask)`. La observación **no contiene** la avería real,
el `case_id` ni la etiqueta.

### 8.4. Acciones

- Acciones `0..29`: preguntar por el síntoma `i`. No se puede repetir.
- Acciones `30..44`: emitir un prediagnóstico de la clase `i − 30`. Termina el
  episodio y produce la recompensa final.
- Máximo de **10 preguntas adicionales** por episodio; al alcanzar el límite
  solo se permiten acciones de diagnóstico.

Las preguntas se construyen con el texto del catálogo, por ejemplo:
`¿Presenta actualmente este síntoma: La luz del ABS permanece encendida?`.
No se solicitan mediciones, desmontajes ni pruebas mecánicas.

### 8.5. Simulación del episodio

1. Se elige un caso de train; el entorno conoce su avería real.
2. Se revela al azar una parte de los síntomas presentes:
   `ceil(0,5·n_presentes)`, con al menos uno si el caso tiene síntomas.
3. El agente decide preguntar o diagnosticar con información incompleta.
4. Si pregunta, el entorno devuelve el valor exacto del síntoma en ese registro
   sintético; el agente actualiza sus máscaras.
5. Al diagnosticar, la etiqueta real se usa **solo** para calcular la
   recompensa. El agente nunca la recibe como entrada.

La interacción simulada usa el dataset sintético del proyecto. No se aplican
probabilidades de 0,85/0,10: ese era el diseño histórico de pruebas
diagnósticas, sustituido en esta etapa.

### 8.6. Configuración

| Parámetro | Valor |
|---|---:|
| Episodios de entrenamiento | 20.000 |
| Learning rate (α) | 0,1 |
| Discount factor (γ) | 0,95 |
| Epsilon inicial / mínimo | 1,0 / 0,05 |
| Decaimiento de epsilon | 0,9995 |
| Semilla | 42 |
| Máximo de preguntas | 10 |
| Coste de cada pregunta | −0,2 |
| Diagnóstico correcto / incorrecto | +10 / −10 |
| Fracción inicial revelada | 0,5 de los síntomas presentes |

La selección de acciones es ε-greedy en entrenamiento; los empates se rompen
de forma aleatoria y reproducible. En evaluación se usa ε = 0 y no se actualiza
la tabla Q.

### 8.7. Entrenamiento y evaluación

- Entrenamiento: solo los 1.050 registros de `train`, con reposición aleatoria.
- Validation: 225 registros, 3 escenarios iniciales por registro; comprobó que
  la política es útil. No se modificaron hiperparámetros con este conjunto.
- Test: 225 registros, 10 escenarios reproducibles por registro (2.250
  episodios). La configuración ya estaba fijada; no se usó para ajustar nada.
- Se reutiliza el análisis de patrones vistos/no vistos de la ETAPA 3 sin
  eliminar duplicados ni cambiar particiones.

### 8.8. Resultados obtenidos

| Conjunto | Accuracy | Precision macro | Recall macro | F1 macro | Preguntas medias | Recompensa media |
|---|---:|---:|---:|---:|---:|---:|
| Validation (675 episodios) | 0,6504 | 0,6524 | 0,6504 | 0,6486 | 0,627 | 2,8821 |
| Test (2.250 episodios) | 0,6240 | 0,6240 | 0,6240 | 0,6222 | 0,716 | 2,3368 |

Porcentaje de diagnósticos correctos en test: 62,40 %. Episodios que alcanzan
el límite de 10 preguntas: 0,13 %. Durante el entrenamiento la recompensa media
por ventana de 500 episodios pasó de −8,36 a 3,32 y el accuracy de la ventana
final fue 0,672. Una política aleatoria daría alrededor de 1/15 ≈ 0,067.

Análisis de patrones en test:

| Subconjunto | Episodios | Accuracy | F1 macro | Preguntas medias | Recompensa media |
|---|---:|---:|---:|---:|---:|
| Patrón visto en train | 1.350 | 0,8133 | 0,8048 | 0,492 | 6,1683 |
| Patrón no visto en train | 900 | 0,3400 | 0,3326 | 1,052 | −3,4104 |

Comportamiento según preguntas (test): con 0 preguntas hubo 1.497 episodios y
accuracy 0,7528; con 1 pregunta, 418 episodios y accuracy 0,6005; a partir de
2 preguntas el accuracy cae por debajo de 0,14. El agente pregunta cuando su
información es ambigua, pero a menudo no acierta incluso después de preguntar.
Esto se interpreta como limitación de la tabla dispersa, no como evidencia de
que preguntar sea perjudicial en un sistema real.

Comparación con Random Forest (mismos 225 casos de test):

| Métrica | Random Forest | Q-Learning |
|---|---:|---:|
| Accuracy | 0,8933 | 0,6240 |
| Precision macro | 0,9014 | 0,6240 |
| Recall macro | 0,8933 | 0,6240 |
| F1 macro | 0,8933 | 0,6222 |
| Preguntas adicionales | 0 (clasificación directa) | 0,716 por episodio |

Random Forest recibe los 30 síntomas de una vez; Q-Learning aprende una
política secuencial con información parcial y sin conocer la etiqueta hasta la
recompensa final. No se concluye que un enfoque sea superior solo por Accuracy.

### 8.9. Persistencia y ejecución

`models/q_learning/agent.json` contiene la tabla Q, los hiperparámetros, el
orden de las 30 características, las 15 clases, la semilla y las recompensas.
También se guardan `metadata.json` y `hyperparameters.json`. La carga no
requiere reentrenar; las pruebas comprueban que conserva el comportamiento.

```bash
.venv\Scripts\python.exe -c "from src.reinforcement.evaluation import run_reinforcement_experiment; run_reinforcement_experiment()"
```

---

## 9. Evaluación comparativa consolidada (ETAPA 5)

### 9.1. Problema del protocolo anterior

Las métricas de la ETAPA 3 usaban una predicción por caso, mientras que las de
la ETAPA 4 resumían diez escenarios iniciales por caso (2.250 episodios). Por
eso no eran directamente comparables. La ETAPA 5 conserva esos resultados
históricos y añade una comparación equivalente, sin reentrenar ni modificar los
modelos guardados.

### 9.2. Protocolo común

- Se verifican los 225 `case_id` de test en el orden original del dataset.
- Random Forest aporta sus 225 predicciones existentes.
- Q-Learning aporta solo el **escenario 0 (semilla 0)** de cada caso. El
  escenario se fija por protocolo antes de mirar los resultados; no se elige el
  de mayor accuracy.
- Se usan las mismas etiquetas, el mismo orden de 15 clases y la misma función
  de cálculo de métricas para ambos modelos.
- `case_id`, `split`, `data_origin` y `diagnosis` no intervienen como features.
- Los otros nueve escenarios se analizan por separado como robustez, sin
  tratarlos como 2250 casos independientes.

### 9.3. Verificación de casos

| Comprobación | Resultado |
|---|---|
| Casos de test | 225 |
| Predicciones de Random Forest | 225 |
| Episodios de Q-Learning | 2250 (10 escenarios × 225 casos) |
| Orden de `case_id` | idéntico al dataset |
| `case_id` duplicados o ausentes | 0 |
| Etiquetas verdaderas | coincidentes con la partición oficial |
| Predicciones válidas | 15 clases permitidas |
| Solapamiento de IDs entre particiones | 0 |
| Metadatos usados como características | no |

### 9.4. Resultados de la comparación principal

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | Casos |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0,8933 | 0,9014 | 0,8933 | 0,8933 | 225 |
| Q-Learning (escenario 0) | 0,6267 | 0,6421 | 0,6267 | 0,6263 | 225 |

Los resultados históricos (Random Forest 0,8933 y Q-Learning 0,6240 sobre
2.250 episodios) permanecen intactos en sus archivos originales. La pequeña
diferencia entre el 0,6240 agregado y el 0,6267 del escenario 0 es variación
entre escenarios, no una mejora obtenida en esta etapa.

### 9.5. Análisis complementario de Q-Learning

| Indicador | Valor |
|---|---:|
| Episodios analizados | 2250 |
| Accuracy global | 0,6240 |
| Precision / Recall / F1 macro | 0,6240 / 0,6240 / 0,6222 |
| Preguntas medias / mediana | 0,716 / 0 |
| Episodios sin preguntas adicionales | 66,53 % |
| Recompensa media | 2,3368 |
| Casos con la misma predicción en los 10 escenarios | 93 de 225 (41,33 %) |
| Predicciones distintas medias por caso | 3,6267 |
| Acuerdo modal medio | 0,6587 |
| Accuracy por escenario | 0,5956–0,6533 (rango 0,0578) |

Los escenarios donde el agente parte de más información inicial aciertan más.
Con 0 preguntas el accuracy es 0,7528; con 1 pregunta baja a 0,6005 y con dos
o más cae por debajo de 0,14. Esto describe limitaciones de la tabla Q dispersa
bajo información parcial, no una recomendación para evitar pruebas en un
taller real.

### 9.6. Diferencias observadas y conclusiones

- Random Forest supera a Q-Learning en las cuatro métricas del protocolo
  común. Recibe los 30 síntomas completos y resuelve en una sola pasada.
- Q-Learning decide de forma secuencial con información parcial, paga un coste
  por cada pregunta y solo conoce la etiqueta al final, como recompensa.
- Las mayores ventajas de Random Forest por F1 aparecen en Transmission
  Solenoid, Wiper Motor y Water Pump; las menores diferencias en Heater Core,
  Brake Caliper y Universal Joint. Ninguna clase supera a Random Forest en F1.
- Las confusiones más visibles son PCV Valve → Heater Core en Random Forest y
  varias confusiones hacia Starter Motor / Catalytic Converter en Q-Learning.
- No se atribuye la diferencia solo al algoritmo: influyen el dataset sintético
  con anclas artificiales, los patrones repetidos, la información inicial
  parcial, la simulación de respuestas y el estado disperso.

### 9.7. Reproducibilidad y artefactos

El escenario 0 se reevaluó desde `models/q_learning/agent.json` con ε = 0 y sin
actualizaciones Q: los 225 episodios coinciden exactamente con los guardados.
No hubo reentrenamiento. Todos los resultados nuevos están en
`reports/comparison/`: `metrics_summary.json`, tablas CSV, seis gráficos y
`informe_etapa_5.md`. El informe técnico contiene el detalle completo,
incluidas las 15 clases y las respuestas a las siete preguntas de análisis.

### 9.8. Ejecución

```bash
.venv\Scripts\python.exe -m src.evaluation.comparison
```

El comando solo escribe en `reports/comparison/`; no modifica los modelos ni
los resultados de las etapas anteriores.

---

## 10. Evaluación experimental final (ETAPA 7)

### 10.1. Protocolo

La ETAPA 7 **no entrena ni ajusta**. Carga
`models/random_forest/random_forest.joblib` y `models/q_learning/agent.json`,
verifica 23 archivos protegidos (0 cambios) y evalúa exactamente los mismos
225 casos de `test` en el orden oficial. Se excluyen como features `case_id`,
`split`, `data_origin` y `diagnosis`.

- Random Forest predice los 30 síntomas de una sola pasada.
- Q-Learning usa `InteractiveDiagnosticEnvironment`: un usuario simulado
  responde «Sí»/«No» leyendo solo el vector de síntomas. El entorno **no
  conoce la avería verdadera**; la etiqueta se consulta después de emitir el
  diagnóstico, únicamente para métricas y recompensa retrospectiva.
- Se mantiene la política greedy (`training=False`, ε = 0), el máximo de 10
  preguntas, el coste de −0,2 por pregunta y las máscaras `known_mask` /
  `positive_mask`. La tabla Q y epsilon quedan sin modificaciones.
- Se evalúan dos condiciones: revelación parcial histórica (0,5 de los
  síntomas presentes, mismas semillas guardadas 0–9) y sin información inicial
  (equivalente al inicio de la interfaz Streamlit).
- La comparación principal es una predicción por modelo y caso (escenario 0,
  semilla 0). Los otros escenarios se reportan como robustez, no como casos
  independientes.

### 10.2. Resultados principales

| Métrica | Random Forest | Q-Learning (revelación parcial, esc. 0) | Q-Learning (sin información, esc. 0) |
|---|---:|---:|---:|
| Accuracy | 0,8933 | 0,6267 | 0,1200 |
| Precision macro | 0,9014 | 0,6421 | 0,1230 |
| Recall macro | 0,8933 | 0,6267 | 0,1200 |
| F1 macro | 0,8933 | 0,6263 | 0,1204 |
| F1 weighted | 0,8933 | 0,6263 | 0,1204 |
| Preguntas medias | No aplica | 0,6889 | 2,4933 |
| Recompensa media | No aplica | 2,3956 | −8,0987 |
| Casos evaluados | 225 | 225 | 225 |

La recompensa combinó +10/−10 por acierto con −0,2 por pregunta; no es un
porcentaje de aciertos. La mejora de Random Forest reproduce el 0,8933
histórico, confirmando que se reevaluó el modelo guardado y no uno reentrenado.

Resultados agregados de los diez escenarios (2.250 episodios por condición):

| Indicador | Revelación parcial | Sin información inicial |
|---|---:|---:|
| Accuracy global | 0,6240 | 0,1178 |
| F1 macro global | 0,6222 | 0,1175 |
| Preguntas medias | 0,7160 | 2,6124 |
| Preguntas máximas | 10 | 10 |
| Episodios en el límite de preguntas | 3 | 21 |
| Recompensa media | 2,3368 | −8,1669 |
| Diagnósticos completados | 2.250 / 2.250 | 2.250 / 2.250 |

### 10.3. Información parcial y patrones repetidos

Random Forest exige los 30 valores binarios: un síntoma no revelado se codifica
como ausente. Con la mitad de los síntomas presentes conocidos su accuracy es
**0,7689** y sin ningún síntoma **0,0667**. Esa aproximación **no es
equivalente** a las máscaras de Q-Learning, que sí distinguen desconocido,
presente y ausente.

Estratificación de los 225 casos según la frecuencia del patrón en train (sin
eliminar filas):

| Grupo | Casos | Accuracy | F1 macro |
|---|---:|---:|---:|
| Sin patrón en train | 90 | 0,8111 | 0,8060 |
| Patrón visto una vez | 31 | 0,9032 | 0,7733 |
| Patrón repetido en train | 104 | 0,9615 | 0,9628 |

La diferencia entre patrones vistos y no vistos confirma que parte del
resultado se apoya en duplicados del generador sintético.

### 10.4. Interpretación

- Random Forest obtiene mayor accuracy, pero recibe la información completa
  en una sola pasada. Q-Learning decide de forma secuencial con información
  parcial y paga un coste por pregunta.
- **No se declara un ganador usando únicamente Accuracy**: los mecanismos de
  aprendizaje, la información disponible y la experiencia de uso son distintos.
- El usuario simulado responde a partir del propio dataset; no hay entrevistas
  ni pruebas mecánicas reales.
- Las confusiones y los errores del agente son propiedades de este experimento
  sintético, no fallos clínicos de las averías.
- Solo hay 15 casos por clase en test; las diferencias pequeñas son sensibles
  a la muestra y no se usaron para ajustar hiperparámetros.

### 10.5. Artefactos y ejecución

Los resultados nuevos están en `reports/stage7/` (`rf_results.json`,
`ql_results.json`, `comparison_results.json`, tablas CSV por caso/clase/pregunta
y seis gráficos) y en `docs/evaluacion_experimental.md`. La justificación del
origen sintético está en `docs/justificacion_dataset_sintetico.md`. Ningún
artefacto de etapas anteriores fue sobrescrito.

```bash
.venv\Scripts\python.exe -m src.evaluation.stage7_comparison
.venv\Scripts\python.exe -m pytest tests/test_stage7_experiments.py -q
```

El primer comando solo escribe en `reports/stage7/` y `docs/`; no ejecuta los
generadores ni los experimentos que entrenan modelos.

---

## 11. Instalación y ejecución

El entorno virtual `.venv` ya fue creado dentro del proyecto. No se cambió la
versión de Python instalada (3.14.8) y las dependencias se instalaron solo en
ese entorno:

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verificar el entorno:

```bash
.venv\Scripts\python.exe --version
.venv\Scripts\python.exe -c "import pandas, numpy, sklearn, joblib, matplotlib, seaborn, streamlit, pytest; print('OK')"
```

Versiones comprobadas: pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1,
joblib 1.6.0, matplotlib 3.11.2, seaborn 0.13.2, streamlit 1.67.0 y pytest 9.2.0. Se
verificó además una predicción simple con `RandomForestClassifier` bajo Python
3.14.8.

Iniciar la aplicación Streamlit (comando de la ETAPA 6):

```bash
.venv\Scripts\python.exe -m streamlit run src/interface/app.py
```

La aplicación se abre en `http://localhost:8501` y no necesita servicios
externos. No reentrena los modelos: solo carga los artefactos guardados.

Ejecutar el experimento completo de Random Forest:

```bash
.venv\Scripts\python.exe -m src.evaluation.random_forest_experiment
```

Ejecutar el experimento completo de Q-Learning (entrena 20.000 episodios y
sobrescribe solo los artefactos `q_learning_*` y `models/q_learning`):

```bash
.venv\Scripts\python.exe -c "from src.reinforcement.evaluation import run_reinforcement_experiment; run_reinforcement_experiment()"
```

Repetir la evaluación comparativa de la ETAPA 7 (solo lectura de modelos y
datos; escribe únicamente en `reports/stage7/` y `docs/`):

```bash
.venv\Scripts\python.exe -m src.evaluation.stage7_comparison
```

Ejecutar pruebas:

```bash
.venv\Scripts\python.exe -m pytest -q
```

Comprobar la integridad del dataset:

```bash
.venv\Scripts\python.exe -m src.data.manifest --check
```

---

## 12. Pruebas automatizadas

Las pruebas cubren:

- Carga del dataset y de los catálogos.
- Esquema, tipos, binariedad, nulos, clases y particiones.
- Identificadores únicos y formato.
- Protección de metadatos frente a features.
- Mapeo de anclas independiente del orden de filas.
- Extracción de las 30 features y separación train/validation/test.
- Codificación/decodificación binaria de 30 bits.
- Historial canónico de pruebas y límite de tres (diseño histórico de la ETAPA 2; el agente guardado usa 10 preguntas).
- Manifiesto: hashes, esquema, clases, síntomas, anclas y particiones.
- Protección de los archivos originales y de sus copias.
- Entrenamiento de Random Forest y conservación de los nombres de features.
- Predicción de las 15 clases y probabilidades por clase.
- Rechazo de metadatos como características.
- Reproducibilidad con la misma semilla.
- Guardado y carga del modelo y de sus metadatos.
- Correspondencia estricta de columnas entre entrenamiento e inferencia.
- Importancias completas y ordenadas.
- Ajuste con train/validation: una prueba intercepta `fit` y comprueba que el
  único entrenamiento del grid usa 1.050 filas, nunca las 225 de test.
- Métricas perfectas, métricas con errores conocidos y serialización JSON.
- Generación de todos los gráficos de evaluación.
- Detección de patrones de test no vistos en train sin modificar los datos.

Pruebas añadidas en la ETAPA 4:

- Inicialización del entorno, máscaras y distinción entre desconocido,
  presente y ausente.
- Acciones permitidas, prohibición de repetir preguntas y límite de 10.
- Recompensas, penalizaciones y ausencia de etiqueta en la observación.
- Actualización de Q, terminalidad, ε-greedy, greedy y reproducibilidad.
- Guardado/carga del agente y conservación de características y clases.
- Entrenamiento con casos de train, historial y separación de particiones.
- Evaluación sin actualizar Q, métricas, análisis de patrones y gráficos.
- Ejecución del experimento completo con una configuración reducida.

Resultado de la suite al cierre de la ETAPA 4: **147 pruebas superadas** con
`.venv\Scripts\python.exe -m pytest -q` (118 de etapas anteriores y 29 nuevas).

Pruebas añadidas en la ETAPA 5 (`tests/test_comparison_protocol.py`):

- Los dos modelos se evalúan sobre los mismos 225 casos de test.
- Una sola predicción por modelo y caso, sin duplicados ni valores ausentes.
- Etiquetas predichas dentro de las 15 clases válidas.
- Métricas verificadas contra la implementación de scikit-learn.
- Matrices de confusión 15 × 15 con 225 casos y traza correcta.
- Los diez escenarios y sus semillas siguen identificados.
- Reevaluación exacta del escenario 0 desde el agente guardado.
- Análisis complementario de 2.250 episodios y 225 casos de estabilidad.
- Rechazo de predicciones desalineadas.
- Reproducibilidad de la ejecución sin escritura (`save=False`).
- Tabla por clase con una fila por avería.
- El análisis no modifica el DataFrame de predicciones principales.
- Hash de los modelos guardados: detecta cualquier reentrenamiento o
  sobrescritura (`tests/test_original_files.py`).

Resultado de la suite al cierre de la ETAPA 5: **160 pruebas superadas** con
`.venv\Scripts\python.exe -m pytest -q` (147 de etapas anteriores y 13 nuevas).

Pruebas añadidas en la ETAPA 6:

- Carga de ambos artefactos y coincidencia de features y clases con los catálogos.
- Conversión a 30 características binarias en orden canónico; rechazo de
  metadatos, síntomas desconocidos y duplicados.
- Predicción única de Random Forest con 15 puntuaciones y reproducibilidad.
- Inicialización, respuestas, máscaras, no repetición de preguntas y límite de
  10 preguntas del agente interactivo.
- Terminación por diagnóstico con tabla Q sin modificaciones y sin etiquetas
  verdaderas en la observación.
- Estado de sesión: cambio de método, reinicio, resultado único, navegación y
  confirmación/discrepancia del mecánico.
- Pruebas de la app con `streamlit.testing.v1.AppTest`: inicio, 30 síntomas,
  validación del formulario, ambos flujos, resultado, comprobación y reinicio.

Resultado de la suite al cierre de la ETAPA 6: **198 pruebas superadas** con
`.venv\Scripts\python.exe -m pytest -q` (160 de etapas anteriores y 38 nuevas).
El manifiesto de integridad se ejecutó en la ETAPA 5 con `--check`: 0 errores y
0 advertencias.

Pruebas añadidas en la ETAPA 7 (`tests/test_stage7_experiments.py`):

- Contrato de los artefactos guardados: 30 features, 15 clases, metadatos
  excluidos, semillas y recompensas configuradas.
- Random Forest evalúa solo los 225 casos de test y coincide con una predicción
  directa del modelo guardado.
- Métricas de Random Forest y de Q-Learning verificadas contra scikit-learn,
  incluidas F1 weighted y matrices de confusión.
- Recompensa retrospectiva, orden de casos y límite de 10 preguntas de Q-Learning.
- Inferencia con observaciones que solo contienen máscaras: la etiqueta no
  interviene en la decisión.
- Reproducibilidad de la ejecución sin escritura y verificación de que la tabla
  Q y epsilon no cambian.
- Protocolo sin reentrenamiento, integridad de 23 archivos y generación de
  artefactos en una copia aislada del proyecto.

Resultado final de la suite al cierre de la ETAPA 7: **210 pruebas superadas**
con `.venv\Scripts\python.exe -m pytest -q` (198 de etapas anteriores y 12
nuevas). El manifiesto se verificó con `--check`: 0 errores y 0 advertencias.

La auditoría final de la ETAPA 8, su ejecución desde un entorno limpio y sus
evidencias se documentan en `docs/auditoria_final.md` y `docs/evidencias/`.
El informe `reports/comparison/informe_etapa_5.md` conserva el estado de esa
etapa; las etapas 6 y 7 lo superan.

---

## 13. Limitaciones conocidas

1. **Datos sintéticos.** No representan averías reales ni frecuencias de taller.
2. **Techo de Bayes ≈ 91 %.** La ausencia de anclas en algunos casos produce
   ambigüedad intrínseca. Un resultado de 90–92 % puede estar cerca del techo,
   no demostrar un rendimiento excepcional.
3. **Patrones duplicados.** Hay 657 patrones únicos para 1.500 filas; el 60 %
   de los casos de test tiene un patrón exacto en train. La partición oficial
   se conserva. El análisis de sensibilidad de la ETAPA 3 muestra 0,8111 de
   Accuracy en patrones no vistos frente a 0,9481 en patrones vistos.
4. **Balance artificial.** 100 casos por clase; la prevalencia real es desigual.
5. **Una sola avería por caso.** No se modela comorbilidad.
6. **Estado Q muy disperso.** Las dos máscaras de 30 bits conservan toda la
   información, pero reducen mucho la generalización: en test el accuracy fue
   0,8133 con patrones vistos y 0,3400 con patrones no vistos.
7. **Validation/test pequeños por clase.** 15 casos por clase; las métricas
   macro tendrán variabilidad.
8. **Interacción simulada.** Las respuestas salen del dataset sintético y no
   representan entrevistas reales con clientes ni resultados de taller.
9. **Importancia no causal.** La importancia de Random Forest depende del
   dataset y del modelo; no identifica mecanismos físicos ni guía una reparación.
10. **Baseline limitado.** `DummyClassifier` solo mide si hay aprendizaje útil
    frente a una regla trivial; no representa un taller real.
11. **Mecanismos distintos.** Random Forest clasifica en una sola pasada;
    Q-Learning decide preguntas secuenciales con información incompleta. No se
    debe comparar solo Accuracy entre modalidades.
12. **Resultados cercanos al techo sintético.** El 0,8933 de Accuracy en test
    está cerca del techo Bayes aproximado de la ETAPA 1; no implica desempeño
    real superior.
13. **Política de preguntas limitada.** En test, la accuracy cae cuando el
    agente pregunta más de una vez (0,6005 con una pregunta y menos de 0,14 con
    dos o más). El coste de −0,2 incentiva decidir pronto; no se optimizó esta
    recompensa con test.
14. **Información inicial parcial.** Se revela una fracción de los síntomas
    presentes; otros escenarios iniciales podrían dar resultados distintos. Se
    usaron 10 semillas por caso para reducir esa dependencia. Como la mayoría
    de los casos tiene solo 2–3 síntomas presentes, el número de subconjuntos
    iniciales distintos es limitado; las semillas también cambian los desempates
    de la política greedy.
15. **Prediagnóstico orientativo.** El agente no confirma averías: la
    comprobación y la reparación corresponden al mecánico.
16. **Sin eficacia clínica o mecánica demostrada.** El entorno es simulado; los
    resultados no proceden de talleres reales.
17. **Escenario principal fijo.** La comparación usa el escenario 0 por
    protocolo. Solo el 41,33 % de los casos mantiene el mismo prediagnóstico en
    los diez escenarios, y el accuracy varía entre 0,5956 y 0,6533. Elegir otro
    escenario habría cambiado las cifras; no se hizo porque no hay justificación
    metodológica para seleccionarlo sobre test.
18. **Diseño de Q-Learning ya documentado.** El agente guardado pregunta por
    síntomas observables (límite 10, coste −0,2) y no ejecuta las 15 pruebas
    diagnósticas planteadas originalmente en `AGENTS.md`. La ETAPA 5 no cambia
    ese funcionamiento; solo lo respeta y lo explica.
19. **Evaluación ETAPA 7 con usuario simulado.** Las respuestas se derivan del
    dataset sintético; no hubo entrevistas reales. La recompensa se calculó
    después de la decisión y no es una medida clínica.
20. **Información parcial no equivalente.** Random Forest codifica el síntoma
    desconocido como ausente; Q-Learning usa máscaras que sí lo distinguen. Sus
    cifras con información incompleta no son directamente comparables.
21. **Sin ganador por una sola métrica.** La diferencia de accuracy entre
    modalidades refleja también la información disponible y el coste de
    interacción. No se presenta a ningún algoritmo como diagnóstico profesional.
22. **Estado inicial distinto en la modalidad interactiva.** El modo de usuario
    parte sin síntomas revelados (`known_mask = 0`, `positive_mask = 0`),
    mientras que el entrenamiento y la evaluación revelan inicialmente una
    fracción de los síntomas presentes. La tabla Q se usa sin modificarla; esta
    diferencia de distribución se documenta y no se corrige en esta etapa.

---

## 14. Próximos pasos

- **ETAPA 3:** finalizada; Random Forest entrenado, evaluado y documentado.
- **ETAPA 4:** finalizada; entorno de preguntas, Q-Learning, entrenamiento,
  evaluación, comparación y documentación completos.
- **ETAPA 5:** finalizada; protocolo común, verificación de casos, métricas,
  análisis de robustez, gráficos, pruebas e informe técnico en
  `reports/comparison/`.
- **ETAPA 6:** finalizada; interfaz Streamlit en español, integrada con los
  modelos guardados y con 38 pruebas nuevas.
- **ETAPA 7:** finalizada; reevaluación de los modelos guardados, justificación
  del dataset sintético, informe experimental en `docs/`, artefactos en
  `reports/stage7/` y 12 pruebas nuevas. Suite final: 210 pruebas superadas.
- **ETAPA 8:** auditoría final realizada. Se verificó integración, pruebas,
  manifiesto e integridad de artefactos protegidos; se aplicaron correcciones
  mínimas documentales y de robustez en interfaz. Quedan pendientes la
  verificación completa en entorno limpio y capturas PNG reales. Ver
  `docs/auditoria_final.md`.

La ETAPA 7 queda cerrada sin reentrenar modelos ni modificar los datos
originales. La ETAPA 8 no modificó dataset, modelos ni resultados
experimentales; cualquier trabajo posterior requiere autorización expresa.

---

## 15. Interfaz Streamlit (ETAPA 6)

### 14.1. Arquitectura

```text
src/interface/
├── app.py                    # configuración de página y navegación lateral
├── pages/
│   ├── home.py               # pantalla principal y advertencias
│   ├── diagnosis.py          # selector de modalidad y flujo elegido
│   ├── results.py            # prediagnóstico y comprobación del mecánico
│   ├── evaluation.py         # métricas históricas de reports/comparison
│   └── information.py        # algoritmos, procedencia y limitaciones
├── components/
│   ├── symptom_form.py       # 30 síntomas del catálogo, agrupados por sistema
│   ├── question_panel.py     # preguntas progresivas y progreso
│   └── diagnosis_result.py   # resultado único y confirmación del mecánico
└── services/
    ├── model_service.py      # carga de artefactos, vector y predicción
    ├── q_session.py          # sesión interactiva con el agente guardado
    └── session_service.py    # claves y transiciones de st.session_state
```

La lógica de aprendizaje sigue en `src/supervised` y `src/reinforcement`. La
interfaz no contiene una implementación paralela de Random Forest ni de
Q-Learning. El módulo `src/reinforcement/interactive.py` añade un entorno de
**solo inferencia** que usa el mismo contrato de máscaras y acciones que el
entorno de entrenamiento, pero sin etiqueta verdadera.

### 14.2. Flujo de utilización

1. **Inicio:** nombre del proyecto, propósito y advertencia de prediagnóstico.
2. **Diagnóstico:** selección de modalidad.
   - **Random Forest:** se marcan los síntomas presentes; el formulario exige al
     menos uno, construye el vector binario de 30 posiciones en el orden
     oficial y llama al modelo guardado. Nunca se reentrena.
   - **Q-Learning:** se crea una entrevista nueva con el agente guardado. El
     agente elige la siguiente pregunta con política greedy (sin exploración);
     el usuario responde «Sí» o «No» y el estado se actualiza con esa respuesta.
     El límite es de 10 preguntas y la tabla Q no se modifica. No se leen
     etiquetas del dataset durante la interacción.
3. **Resultado:** una sola avería, su sistema según el catálogo, el método, los
   síntomas considerados y la recomendación de revisión mecánica. El detalle
   técnico de Random Forest muestra la distribución de votos del modelo (no una
   probabilidad clínica) y un gráfico de importancias que no se interpreta como
   explicación causal. Las métricas históricas están en la sección Evaluación.
4. **Comprobación:** el mecánico confirma o indica otra avería del catálogo.
   El registro vive solo en `st.session_state`; no genera datos de entrenamiento.
5. **Nuevo diagnóstico:** limpia resultado, preguntas, respuestas y
   comprobación, y vuelve a la pantalla de diagnóstico.

### 14.3. Estado y reproducibilidad

- La navegación, el método, el identificador de diagnóstico, la sesión de
  preguntas, el resultado y la comprobación tienen claves explícitas en
  `SessionKeys`.
- Las claves de los widgets incluyen el identificador de diagnóstico, de modo
  que un reinicio no reutiliza estados de formularios anteriores.
- La semilla de la entrevista Q-Learning es `42 + identificador de diagnóstico`;
  solo interviene para resolver empates de la política, igual que en la
  evaluación histórica.
- No se modifica `requirements.txt`: `streamlit==1.67.0` ya estaba declarado.

### 14.4. Limitaciones de la aplicación

- El prediagnóstico es orientativo; no sustituye la inspección de un mecánico.
- El dataset es sintético y sus resultados no representan un taller real.
- La modalidad de preguntas puede decidir con poca información; su tabla Q es
  dispersa y no generaliza igual ante patrones no vistos.
- La comprobación del mecánico desaparece al cerrar la sesión del navegador: no
  se persiste ni se usa para mejorar los modelos.
- Las capturas de pantalla no se incluyeron: el entorno de ejecución es
  headless y la herramienta de navegador no pudo mostrar una pestaña visible
  para capturarlas. La verificación se realizó con `AppTest` y con el servidor
  Streamlit iniciado localmente.
