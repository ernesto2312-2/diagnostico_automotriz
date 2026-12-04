# Dataset de diagnóstico automotriz — versión inicial

## Resumen
- 1.500 registros sintéticos.
- 15 clases de averías.
- 30 variables binarias de síntomas (15 pares).
- 100 registros por clase.
- Partición estratificada: 70% entrenamiento, 15% validación y 15% prueba.
- Semilla aleatoria: `20261122`.
- Todos los registros tienen `data_origin=synthetic`.

## Fuente de conocimiento
Los nombres de las clases y los 30 síntomas de referencia se seleccionaron de los registros del conjunto
"Automotive Faults Dataset for Diagnostic and Maintenance Systems", publicado en Zenodo:
https://doi.org/10.5281/zenodo.15626055

Los síntomas originales se conservan en `catalogo_sintomas.csv`. Las traducciones al español son etiquetas
de interfaz; no sustituyen los textos originales.

## Clases incluidas
ABS Wheel Speed Sensor; Brake Caliper; AC Compressor; Heater Core; Water Pump; Universal Joint;
Starter Motor; Wiper Motor; Catalytic Converter; Ignition Wire Set; Fuel Filter; PCV Valve;
Fuel Pump; Transmission Solenoid; Wheel Bearing.

Se excluyó `Battery Replacement` porque describe una intervención de mantenimiento, no una avería.
También se excluyeron categorías genéricas como procedimientos de diagnóstico que no representan una
avería concreta.

## Cómo se generaron los registros
Para cada caso se activaron dos síntomas ancla asociados en Zenodo a la clase asignada:
- Primer síntoma: probabilidad de presencia 0,88.
- Segundo síntoma: probabilidad de presencia 0,82.
- Cada uno de los otros 28 síntomas: probabilidad independiente de presencia 0,025.

Estas probabilidades son parámetros heurísticos de simulación. No proceden de mediciones, historiales
de taller, estudios epidemiológicos ni frecuencias publicadas. Se eligieron para producir casos con
variabilidad y algo de ruido, manteniendo la relación con la clase fuente.

## Interpretación y limitaciones
**Este archivo NO contiene 1.500 diagnósticos reales.** Es un conjunto sintético derivado de asociaciones
de conocimiento experto publicadas en Zenodo. El JSON de origen aporta registros descriptivos con dos
síntomas y pasos de comprobación; no aporta una matriz de observaciones de vehículos etiquetadas con
averías confirmadas ni probabilidades empíricas.

Por tanto:
1. No se debe presentar la exactitud obtenida con este dataset como evidencia de rendimiento en talleres.
2. Un clasificador puede aprender las reglas de generación, no necesariamente el comportamiento del parque automotor real.
3. Las dos variables ancla por clase hacen que el problema sea artificialmente sencillo.
4. La clase real debe confirmarse mediante inspección y pruebas mecánicas.
5. Para una evaluación externa se necesitarán casos reales anonimizados y etiquetas confirmadas por mecánicos.

## Uso de las particiones
- `train`: entrenamiento.
- `validation`: ajuste de hiperparámetros y decisiones de diseño.
- `test`: evaluación final, no usar para entrenar ni ajustar.
- No utilizar `case_id`, `split` ni `data_origin` como características predictoras.
- Las características son exclusivamente las 30 columnas `s01_a` ... `s15_b`.
- La variable objetivo es `diagnosis`.

## Uso en la comparación de algoritmos
Random Forest y Q-Learning deben utilizar las mismas clases, características y particiones. Para Q-Learning,
la formulación del estado/acción y el procedimiento de interacción/recompensa deben documentarse aparte.
La partición `test` debe permanecer intacta hasta la evaluación final.
