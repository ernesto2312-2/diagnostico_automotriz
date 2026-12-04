# Informe técnico — ETAPA 5: auditoría y consolidación de la evaluación

Generado: 2026-11-29T16:53:15.483496+00:00. Datos: **sintéticos**. Prototipo académico; no constituye diagnóstico profesional.

## 1. Objetivo y alcance

Verificar que Random Forest y Q-Learning se comparan sobre exactamente los mismos 225 casos de `test` y calcular métricas equivalentes con una predicción por modelo y caso. No se reentrenaron modelos, no se cambiaron hiperparámetros, no se modificaron los CSV originales ni las particiones.

## 2. Protocolo común aplicado

- Random Forest: las 225 predicciones guardadas en la ETAPA 3.
- Q-Learning: únicamente el escenario inicial 0 (semilla 0) de la ETAPA 4.
- Mismo orden de casos, mismas etiquetas y mismas 15 clases para ambos.
- Métricas calculadas con la misma función (`compute_classification_metrics`).
- Los 2.250 episodios completos se analizan aparte como prueba de robustez; no se usaron para elegir el escenario principal.

## 3. Verificación de casos

| Comprobación | Resultado |
|---|---|
| Casos de test | 225 |
| Predicciones de Random Forest | 225 |
| Episodios de Q-Learning | 2250 |
| Escenarios identificados | 10 |
| Mismo orden de case_id | sí |
| case_id duplicados o ausentes | 0 |
| Etiquetas verdaderas coincidentes | sí |
| Predicciones dentro de las 15 clases | sí |
| Solapamiento de IDs entre particiones | {'train_vs_validation': 0, 'train_vs_test': 0, 'validation_vs_test': 0} |
| Metadatos usados como características | no |
| Restricción de entrenamiento | Las pruebas de las etapas 3 y 4 comprueban que el ajuste usa solo train/validation; la ETAPA 5 no entrena ni ajusta modelos. |

## 4. Comparación principal (una predicción por modelo y caso)

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | Casos |
|---|---|---|---|---|---|
| Random Forest | 0,8933 | 0,9014 | 0,8933 | 0,8933 | 225 |
| Q-Learning (escenario 0) | 0,6267 | 0,6421 | 0,6267 | 0,6263 | 225 |

Random Forest obtiene el mayor valor en las cuatro métricas bajo este protocolo. La diferencia no se atribuye únicamente al algoritmo: Random Forest recibe los 30 síntomas completos y Q-Learning parte de información parcial, con una tabla Q dispersa y respuestas simuladas.

## 5. Resultados por clase (F1)

| Avería | n | F1 RF | F1 QL | Diferencia |
|---|---|---|---|---|
| ABS Wheel Speed Sensor | 15 | 0,9032 | 0,6667 | 0,2366 |
| AC Compressor | 15 | 1,0000 | 0,7742 | 0,2258 |
| Brake Caliper | 15 | 0,8148 | 0,6154 | 0,1994 |
| Catalytic Converter | 15 | 0,9333 | 0,6452 | 0,2882 |
| Fuel Filter | 15 | 0,9333 | 0,6400 | 0,2933 |
| Fuel Pump | 15 | 0,9375 | 0,6471 | 0,2904 |
| Heater Core | 15 | 0,7879 | 0,6452 | 0,1427 |
| Ignition Wire Set | 15 | 0,9375 | 0,6207 | 0,3168 |
| PCV Valve | 15 | 0,7586 | 0,5517 | 0,2069 |
| Starter Motor | 15 | 0,8485 | 0,6111 | 0,2374 |
| Transmission Solenoid | 15 | 0,9286 | 0,5161 | 0,4124 |
| Universal Joint | 15 | 0,8462 | 0,6452 | 0,2010 |
| Water Pump | 15 | 0,9655 | 0,6000 | 0,3655 |
| Wheel Bearing | 15 | 0,9655 | 0,7500 | 0,2155 |
| Wiper Motor | 15 | 0,8387 | 0,4667 | 0,3720 |

Mayores diferencias a favor de Random Forest: Transmission Solenoid (0,4124), Wiper Motor (0,3720), Water Pump (0,3655).

Clases con menor diferencia a favor de Random Forest (Q-Learning relativamente más cercano): Heater Core (0,1427), Brake Caliper (0,1994), Universal Joint (0,2010).

Confusiones más frecuentes (Random Forest):

| Clase real | Predicha | Casos |
|---|---|---|
| PCV Valve | Heater Core | 4 |
| Heater Core | Fuel Pump | 2 |
| ABS Wheel Speed Sensor | Ignition Wire Set | 1 |

Confusiones más frecuentes (Q-Learning):

| Clase real | Predicha | Casos |
|---|---|---|
| ABS Wheel Speed Sensor | Starter Motor | 2 |
| Brake Caliper | Catalytic Converter | 2 |
| Brake Caliper | Starter Motor | 2 |

## 6. Análisis complementario de Q-Learning (2.250 episodios)

Estos resultados describen estabilidad ante distintas informaciones iniciales; **no son 2.250 casos independientes**.

| Indicador | Valor |
|---|---|
| Accuracy global | 0,6240 |
| Precision macro | 0,6240 |
| Recall macro | 0,6240 |
| F1 macro | 0,6222 |
| Preguntas medias | 0,7160 |
| Mediana de preguntas | 0,0000 |
| Máximo de preguntas | 10 |
| Recompensa media | 2,3368 |
| Tasa límite de preguntas | 0,0013 |
| Casos con la misma predicción en los 10 escenarios | 93 |
| Proporción de casos estables | 0,4133 |
| Predicciones distintas medias por caso | 3,6267 |
| Acuerdo modal medio | 0,6587 |
| Accuracy mínimo entre escenarios | 0,5956 |
| Accuracy máximo entre escenarios | 0,6533 |
| Rango de accuracy entre escenarios | 0,0578 |

La mayoría de los episodios no requiere preguntas adicionales; cuando el agente pregunta suele encontrarse en situaciones ambiguas. El detalle completo está en `scenario_metrics.csv`, `question_distribution.csv` y `stability_by_case.csv`.

## 7. Respuestas a las preguntas de análisis

1. **Mejor resultado en la comparación principal:** Random Forest, en las cuatro métricas, con el mismo protocolo de 225 casos y una predicción por modelo.
2. **Averías favorables a cada método:** véase la tabla por clase y las listas anteriores; las diferencias se interpretan con cautela por el reducido soporte (15 casos por clase en test).
3. **Clases con más confusiones:** las listas de pares real/predicho de la sección 5; se concentran en síntomas compartidos y patrones sintéticos ambiguos.
4. **Preguntas de Q-Learning:** media 0,7160, mediana 0,0000; 0,6653 de los episodios no pregunta.
5. **Estabilidad:** 0,4133 de los casos mantiene el mismo prediagnóstico en los diez escenarios; el rango de accuracy entre escenarios es de 0,0578.
6. **Diferencia de mecanismos:** clasificación directa con información completa frente a política secuencial con información parcial, coste por pregunta y recompensa final. No son procedimientos intercambiables.
7. **Limitaciones:** dataset sintético con anclas artificiales y patrones repetidos, simulación de respuestas, estado disperso con baja generalización, muestras pequeñas por clase y ninguna validación en taller real.

## 8. Reproducibilidad del escenario principal

Escenario 0, semilla 0: reproducido exactamente = True (225 episodios comparados). Reevaluación del agente guardado; no hubo entrenamiento, ajuste ni modificación de models/q_learning/agent.json.

## 9. Limitaciones que permanecen

- Los resultados no son evidencia de eficacia en un taller real.
- La comparación principal fija el escenario 0 por protocolo; otras condiciones iniciales producen resultados diferentes (sección 6).
- La implementación de Q-Learning guardada pregunta por síntomas observables, con límite de 10 preguntas y coste −0,2; difiere del diseño original de 15 pruebas diagnósticas de `AGENTS.md`, documentado en la ETAPA 4. Esta etapa no modifica ese funcionamiento.
- El análisis por clase usa 15 casos por clase en test: las diferencias puntuales no son conclusiones estadísticas robustas.
- **Estado histórico ETAPA 5:** al cierre de esa etapa, la interfaz Streamlit y las pruebas integrales finales seguían pendientes. Las ETAPAS 6 y 7 cubrieron esos entregables; este informe se conserva como registro de la ETAPA 5.

## 10. Artefactos generados

- `reports/comparison/primary_predictions.csv`
- `reports/comparison/per_class_metrics.csv`
- `reports/comparison/confusion_random_forest.csv`
- `reports/comparison/confusion_q_learning.csv`
- `reports/comparison/scenario_metrics.csv`
- `reports/comparison/question_distribution.csv`
- `reports/comparison/stability_by_case.csv`
- `reports/comparison/metrics_summary.json`
- `reports/comparison/metrics_comparison.png`
- `reports/comparison/confusion_random_forest.png`
- `reports/comparison/confusion_q_learning.png`
- `reports/comparison/q_learning_scenario_accuracy.png`
- `reports/comparison/q_learning_question_distribution.png`
- `reports/comparison/per_class_f1_comparison.png`
- `reports/comparison/informe_etapa_5.md`
