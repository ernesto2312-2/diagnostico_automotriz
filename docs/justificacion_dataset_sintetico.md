# Justificación metodológica del dataset sintético

> **Declaración explícita:** el dataset utilizado en este proyecto es **sintético**.
> No contiene 1.500 diagnósticos reales, no procede de talleres ni reproduce
> frecuencias de averías de una población de vehículos. Los resultados
> experimentales obtenidos con él no son evidencia de precisión diagnóstica real.

---

## 6.1. Motivo de selección

La disponibilidad pública de registros que relacionen síntomas observables con
averías **verificadas** es limitada: los catálogos publicados suelen describir
conocimiento experto (síntomas típicos y pasos de comprobación), no matrices de
casos reales etiquetados por mecánicos.

Para un proyecto académico cuyo objetivo es **comparar dos mecanismos de
aprendizaje** bajo condiciones controladas, se optó por un conjunto sintético
que permite:

- fijar exactamente 15 clases y 30 síntomas;
- controlar la distribución de registros (100 por clase);
- controlar la partición train/validation/test (70 % / 15 % / 15 %);
- repetir los experimentos con una semilla pública (20261122);
- evitar el uso de datos personales o de registros de talleres sin autorización.

Esta decisión **no implica equivalencia** con registros obtenidos de vehículos
reales. El dataset es una herramienta de experimentación, no una muestra
representativa del parque automotor.

---

## 6.2. Procedencia y generación

### Archivos fuente utilizados

| Archivo | Función |
|---|---|
| `catalogo_averias.csv` | 15 averías, sistema asociado, dos síntomas de referencia por avería y subcategoría del catálogo de origen. |
| `catalogo_sintomas.csv` | 30 variables `s01_a` … `s15_b`, texto original, etiqueta en español, clase, sistema y nota de origen. |
| `generar_dataset.py` | Generador reproducible, conservado sin modificaciones. |
| `metodologia_y_limitaciones.md` | Documentación original de la generación y sus límites. |
| `data/metadata/manifest_integridad.json` | Hashes SHA-256, esquema, clases, síntomas, anclas y particiones. |

### Procedencia documentada de los catálogos

Según `metodologia_y_limitaciones.md` y `README.md`, los nombres de las 15
clases y los 30 síntomas originales se seleccionaron del conjunto
*Automotive Faults Dataset for Diagnostic and Maintenance Systems*, publicado
en Zenodo con DOI [10.5281/zenodo.15626055](https://doi.org/10.5281/zenodo.15626055).
La columna `source_note` de `catalogo_sintomas.csv` declara «Síntoma literal del
registro Zenodo» para cada síntoma. Los textos en español son **etiquetas de
interfaz** creadas en el proyecto; no sustituyen los textos originales.

En esta etapa no se realizó una verificación externa nueva del contenido del
DOI: la procedencia se reporta tal como está documentada en los archivos del
proyecto. No se atribuye a esa fuente ninguna probabilidad de aparición de
síntomas ni ningún resultado de los modelos.

### Clasificación de la información

| Tipo | Información | Origen verificable dentro del proyecto |
|---|---|---|
| Procedente de catálogos | Nombres de averías, textos originales de síntomas, sistema de cada avería, pares de síntomas ancla | `catalogo_averias.csv`, `catalogo_sintomas.csv` y `build_anchor_mapping()` en `src/data/catalogs.py` |
| Respaldada por fuente externa documentada | Existencia del conjunto Zenodo y su DOI | `metodologia_y_limitaciones.md` y `README.md` |
| Regla sintética del generador | Probabilidades 0,88 / 0,82 / 0,025, semilla 20261122, 100 casos por clase, partición 70/15/15, una sola avería por caso | `generar_dataset.py`, inspeccionado sin modificar |
| Decisión de diseño del proyecto | Excluir `Battery Replacement` por ser mantenimiento y excluir categorías genéricas de diagnóstico | `metodologia_y_limitaciones.md` |

### Funcionamiento del generador

`generar_dataset.py` ejecuta, con `np.random.default_rng(20261122)`, este
procedimiento para cada clase y para cada uno de sus 100 casos:

1. Crea un vector de 30 ceros.
2. Activa el primer síntoma ancla con probabilidad **0,88**.
3. Activa el segundo síntoma ancla con probabilidad **0,82**.
4. Activa cada uno de los otros 28 síntomas de forma independiente con
   probabilidad **0,025**.
5. Escribe `case_id` con formato `CASE-XX-NNN` (`XX` = clase, `NNN` = caso dentro de la clase), los 30 síntomas, `diagnosis` y
   `data_origin = synthetic`.
6. Mezcla los índices de cada clase con la misma semilla y asigna 70 casos a
   `train`, 15 a `validation` y 15 a `test`.

Las probabilidades son **parámetros heurísticos de simulación**, elegidos para
producir variabilidad y algo de ruido. No proceden de medición, historial de
taller, estudio epidemiológico ni frecuencia publicada. El generador asigna una
sola avería por caso: no modela averías concurrentes.

La asignación de anclas se verifica en el proyecto mediante
`build_anchor_mapping()`, que resuelve los síntomas por contenido (clase +
texto original) y exige que cada una de las 30 variables pertenezca a una sola
clase. Así, reordenar los catálogos no cambia el contrato de features.

### Criterios utilizados para asignar diagnósticos

La etiqueta `diagnosis` no se infiere de los síntomas generados: se asigna
antes de generar el vector, recorriendo las 15 filas de `catalogo_averias.csv`.
Los síntomas ancla se activan según la clase asignada. Por tanto, el problema
que aprenden los modelos es recuperar una regla de generación conocida, no
reconstruir una relación clínica observada.

---

## 6.3. Estructura del dataset

| Característica | Valor |
|---|---|
| Registros | 1.500 |
| Clases de avería | 15 |
| Registros por clase | 100 |
| Variables de síntoma | 30 binarias (`s01_a` … `s15_b`), 0 = ausente, 1 = presente |
| Particiones | 1.050 train / 225 validation / 225 test (70/15/15 por clase) |
| Semilla de generación | 20261122 |
| Valor de `data_origin` | `synthetic` en todas las filas |
| Valores nulos | 0, según la auditoría y la validación del proyecto |
| `case_id` | Único, formato `CASE-XX-NNN` (`XX` = clase 01–15, `NNN` = caso 001–100) |
| Duplicados exactos de fila | No: `case_id` es único. Sí existen vectores de 30 síntomas repetidos: 657 patrones únicos para 1.500 registros, según la auditoría de la ETAPA 1 |
| Metadatos excluidos de las features | `case_id`, `split`, `data_origin` y la etiqueta `diagnosis` |

### ¿Por qué estas dimensiones?

- **30 síntomas permiten 15 pares ancla**, uno por avería, y son suficientes
  para probar tanto clasificación directa (Random Forest) como decisión
  secuencial (Q-Learning) sobre el mismo alfabeto de observaciones.
- **15 clases equilibradas** facilitan el análisis macro por clase y evitan que
  una clase mayoritaria domine las métricas. El equilibrio es artificial: no
  representa prevalencia real.
- **100 casos por clase** dan 15 casos de test por avería. Es una muestra
  pequeña: las métricas por clase pueden variar bastante con pocos cambios.
- **La partición existente se respeta**: `split_dataset()` no recalcula ni
  remuestrea. El manifiesto verifica hashes, conteos y ausencia de solapamiento
  de identificadores entre particiones.

---

## 6.4. Representatividad

Los 30 síntomas se organizan en el catálogo por sistemas del vehículo: ABS,
frenos, aire acondicionado, calefacción, refrigeración del motor, transmisión,
arranque, limpiaparabrisas, emisiones, encendido, alimentación, componentes del
motor, combustible, ruedas y otros. Esa organización motiva la lectura del
problema desde subsistemas, pero **no constituye un modelo físico validado**.

Las 15 categorías se seleccionaron del catálogo de origen. Se excluyó
`Battery Replacement` porque describe una intervención de mantenimiento y no
una avería concreta; también se excluyeron categorías genéricas de
procedimientos de diagnóstico. La lista final cubre 15 averías concretas, no
todas las averías posibles.

La relación síntoma–avería del dataset es consecuencia directa de las reglas del
generador. En la ETAPA 1 se detectó que las anclas están muy diferenciadas
entre clases, lo que puede producir resultados artificialmente elevados; en la
ETAPA 3 se cuantificó el efecto: el 60 % de los casos de test tiene un patrón
exacto en train y el accuracy baja de 0,9481 (patrones vistos) a 0,8111 (patrones
no vistos). Estos análisis se conservan como advertencia metodológica.

**No se afirma** que las 15 clases sean representativas de todas las averías,
que sus frecuencias coincidan con las de un taller, ni que las relaciones
generadas reproduzcan la variabilidad real de vehículos, marcas, edades o
condiciones de uso.

---

## 6.5. Limitaciones

1. **Los registros son sintéticos.** No son diagnósticos reales.
2. **Las distribuciones dependen de las reglas del generador.** Las
   probabilidades 0,88, 0,82 y 0,025 son hipótesis, no estadísticas observadas.
3. **Simplificación de relaciones.** Cada clase se define por dos síntomas ancla
   más ruido independiente; no se modelan mecanismos físicos, comorbilidad ni
   dependencias entre síntomas.
4. **Variabilidad limitada.** Es posible que los patrones generados no cubran
   la variedad de manifestaciones de averías en vehículos reales.
5. **Patrones repetidos.** Existen vectores de síntomas idénticos dentro y entre
   particiones; parte del rendimiento puede apoyarse en memorización de patrones.
6. **Clases artificialmente balanceadas.** 100 casos por clase no reflejan la
   prevalencia real.
7. **Rendimiento no trasladable.** Un buen resultado aquí no garantiza el mismo
   comportamiento en un taller.
8. **Trabajo futuro.** La validación con registros reales anonimizados y
   diagnósticos confirmados por mecánicos queda pendiente.
9. **Interacción simulada.** En Q-Learning las respuestas salen del dataset; no
   son entrevistas reales ni pruebas mecánicas. Las recompensas y su coste son
   parámetros experimentales.

---

## 6.6. Validez experimental

| Dimensión | Qué se puede afirmar | Qué no se puede afirmar |
|---|---|---|
| **Validez técnica** | Los datos permiten entrenar y ejecutar Random Forest y Q-Learning según sus contratos: 30 features binarias, 15 clases, particiones separadas y artefactos reproducibles. | Que el esquema del dataset sea clínicamente completo. |
| **Validez experimental** | Permite experimentos controlados y comparar ambos enfoques bajo condiciones definidas: mismos casos de test, semillas fijas, métricas comunes y análisis de sensibilidad. | Que la diferencia de resultados se deba únicamente al algoritmo; influyen la información disponible, las anclas y los patrones repetidos. |
| **Validez práctica** | Constituye un prototipo académico y una base para diseñar una validación futura. | Que el sistema tenga precisión equivalente en vehículos reales sin validación externa con averías verificadas. |

La distinción es esencial: **validez técnica ≠ validez experimental ≠ validez
práctica**. Esta etapa demuestra las dos primeras dentro del entorno sintético;
la tercera sigue sin demostrarse.
