# Informe de resultados experimentales — ETAPA 7

> **Prototipo académico con datos sintéticos.** Los resultados no son diagnósticos profesionales ni evidencia de rendimiento en vehículos reales.

## 1. Objetivos de la evaluación

Evaluar, sin reentrenar ni modificar los artefactos guardados, el comportamiento de Random Forest y Q-Learning sobre el conjunto oficial de prueba; comparar sus métricas, coste de interacción y respuesta ante información parcial; y documentar el alcance y las limitaciones del dataset sintético.

## 2. Protocolo experimental

- Se cargaron `models/random_forest/random_forest.joblib` y `models/q_learning/agent.json` sin entrenamiento ni ajuste.
- Random Forest predijo los 225 casos de `test` con las 30 columnas en el orden guardado. `case_id`, `split`, `data_origin` y `diagnosis` no fueron predictores.
- Q-Learning usó `InteractiveDiagnosticEnvironment`: un usuario simulado responde sí/no leyendo solo síntomas; la etiqueta verdadera se consultó después de la decisión, exclusivamente para métricas y recompensa retrospectiva.
- Política greedy fija (`training=False`, ε = 0), máximo 10 preguntas, coste −0,2, máscaras `known_mask`/`positive_mask` y semillas guardadas 0–9.
- Se evaluaron dos condiciones de Q-Learning: revelación parcial histórica (0,5 de los síntomas presentes) y sin información inicial (interfaz Streamlit).
- La comparación principal usa una predicción por modelo y caso (escenario 0). Los otros escenarios se reportan como robustez, no como casos independientes.
- Verificación de integridad: 23 archivos protegidos, 0 cambios. El generador del dataset no se ejecutó.

## 3. Características del conjunto de prueba

| Característica | Valor |
|---|---|
| Registros totales | 1500 |
| Síntomas binarios | 30 |
| Clases de avería | 15 |
| Train / validation / test | 1050 / 225 / 225 |
| Casos de test por clase | 15 |
| Valores nulos en el dataset | 0 |
| Patrones de síntomas únicos (dataset completo) | 657 |
| `case_id` únicos | True |
| Casos de test con patrón no visto en train | 90 |
| Procedencia declarada | synthetic |

El dataset es sintético: las clases están balanceadas artificialmente y los síntomas ancla proceden de catálogos, no de observaciones clínicas. La justificación detallada está en `docs/justificacion_dataset_sintetico.md`.

## 4. Resultados de Random Forest

| Métrica | Modelo guardado |
|---|---:|
| Accuracy | 0,8933 |
| Precision macro | 0,9014 |
| Recall macro | 0,8933 |
| F1 macro | 0,8933 |
| F1 weighted | 0,8933 |
| Casos/episodios | 225 |

Análisis por clase y patrones:

- Mejor F1: AC Compressor (1,0000).
- Peor F1: PCV Valve (0,7586).
- Clases con F1 < 0,85: Starter Motor, Universal Joint, Wiper Motor, Brake Caliper, Heater Core, PCV Valve.
- Clases más predichas: Heater Core (18), Starter Motor (18), Fuel Pump e Ignition Wire Set (17 cada una, empatadas).
- Clases menos predichas: Transmission Solenoid, Brake Caliper, Universal Joint.

Patrones repetidos (estratificación sin eliminar filas):

| Grupo | Casos | Accuracy | F1 macro |
|---|---|---|---|
| sin_patron_en_train | 90 | 0,8111 | 0,8060 |
| patrón_visto_una_vez | 31 | 0,9032 | 0,7733 |
| patrón_repetido_en_train | 104 | 0,9615 | 0,9628 |

Tiempo de inferencia: 0,3023 ms/caso en lote y 48,4659 ms/caso uno a uno. Depende del equipo; no mide calidad diagnóstica.

## 5. Resultados de Q-Learning

Protocolo histórico, escenario principal (225 episodios):

| Métrica | Q-Learning (revelación parcial) |
|---|---:|
| Accuracy | 0,6267 |
| Precision macro | 0,6421 |
| Recall macro | 0,6267 |
| F1 macro | 0,6263 |
| F1 weighted | 0,6263 |
| Casos/episodios | 225 |

Condición sin información inicial, escenario principal:

| Métrica | Q-Learning (sin información inicial) |
|---|---:|
| Accuracy | 0,1200 |
| Precision macro | 0,1230 |
| Recall macro | 0,1200 |
| F1 macro | 0,1204 |
| F1 weighted | 0,1204 |
| Casos/episodios | 225 |

Comportamiento de la interacción (2.250 episodios por protocolo):

| Indicador | Revelación parcial | Sin información inicial |
|---|---|---|
| Accuracy global | 0,6240 | 0,1178 |
| F1 macro global | 0,6222 | 0,1175 |
| Preguntas medias | 0,7160 | 2,6124 |
| Preguntas máximas | 10 | 10 |
| Diagnósticos completados | 1,0000 | 1,0000 |
| Recompensa media | 2,3368 | -8,1669 |
| Episodios en el límite | 3 | 21 |

La recompensa no es precisión: combina +10/−10 por acierto con −0,2 por pregunta. La tabla Q no se modificó en ningún protocolo (True).

Rendimiento según información inicial y patrones:

| Grupo | Episodios | Accuracy | F1 macro | Preguntas medias |
|---|---|---|---|---|
| 0 | 40 | 0,1500 | 0,0286 | 2,4750 |
| 1 | 1200 | 0,8817 | 0,8776 | 0,3008 |
| 2 | 940 | 0,3564 | 0,3446 | 1,1160 |
| 3 | 70 | 0,0714 | 0,0428 | 1,4571 |

## 6. Comparación de ambos algoritmos

| Criterio | Random Forest | Q-Learning |
|---|---|---|
| Enfoque de aprendizaje | Supervisado (RandomForestClassifier guardado) | Por refuerzo (Q-Learning tabular con tabla Q dispersa guardada) |
| Información necesaria | Los 30 síntomas introducidos de una vez | Respuestas progresivas sobre síntomas observables |
| Cantidad de interacciones | Una entrada de síntomas y una predicción | Preguntas sucesivas hasta diagnosticar (máximo 10) |
| Métricas de clasificación | Accuracy 0,8933, F1 macro 0,8933, F1 weighted 0,8933 | Accuracy 0,6267, F1 macro 0,6263, F1 weighted 0,6263 |
| Cantidad de preguntas | No aplica (clasificación directa) | Media 0,7160, máximo 10, completados 1,0000 |
| Tiempo de inferencia | 0,3023 ms/caso (lote de 225) | 0,1292 ms/episodio (escenario principal) |
| Comportamiento con información parcial | Accuracy 0,7689 con la mitad de síntomas presentes codificados como conocidos y 0,0667 sin síntomas; el desconocido se codifica como ausente | Accuracy 0,6267 con revelación parcial y 0,1200 sin información inicial; usa máscaras known_mask/positive_mask |

Random Forest obtiene mayor accuracy en el protocolo principal, pero recibe los 30 síntomas de una vez. Q-Learning decide con información parcial, paga un coste por pregunta y solo conoce la etiqueta al final. No se declara un algoritmo ganador usando únicamente Accuracy: sus mecanismos y experiencia de uso son distintos.

## 7. Análisis de las matrices de confusión

Confusiones más frecuentes de Random Forest (escenario principal):

| Clase real | Predicha | Casos |
|---|---|---|
| PCV Valve | Heater Core | 4 |
| Heater Core | Fuel Pump | 2 |
| ABS Wheel Speed Sensor | Ignition Wire Set | 1 |
| Brake Caliper | ABS Wheel Speed Sensor | 1 |
| Brake Caliper | Heater Core | 1 |

Confusiones más frecuentes de Q-Learning (escenario principal):

| Clase real | Predicha | Casos |
|---|---|---|
| ABS Wheel Speed Sensor | Starter Motor | 2 |
| Brake Caliper | Catalytic Converter | 2 |
| Brake Caliper | Starter Motor | 2 |
| Heater Core | Transmission Solenoid | 2 |
| PCV Valve | Fuel Pump | 2 |

Las confusiones observadas en la tabla anterior corresponden al escenario principal con revelación parcial y se agravan cuando el agente no conoce los síntomas presentes. Conviene leerlas como propiedad del experimento sintético, no como fallos clínicos; esta auditoría no añade un análisis causal adicional sobre por qué cada par se confunde.

## 8. Interpretación de los resultados

- Los votos de Random Forest no son probabilidades clínicas calibradas.
- La similitud entre el 0,8933 histórico y el resultado actual confirma que se reevaluó el mismo modelo guardado, no uno reentrenado.
- La diferencia entre accuracy con patrones vistos y no vistos muestra el efecto de los duplicados sintéticos; en Random Forest el rango es 0,8111–0,9615.
- Q-Learning emite un diagnóstico secuencial sin recibir la etiqueta verdadera; sus recompensas no deben interpretarse como aciertos.
- La interfaz Streamlit y este experimento son modalidades distintas de interacción; sus diferencias se documentan, no se ocultan.

## 9. Limitaciones experimentales

- Dataset sintético con anclas artificiales y 100 casos por clase.
- Solo 15 casos por clase en test: las diferencias puntuales son sensibles a la muestra.
- Respuestas de usuario simuladas a partir del propio dataset; no hay entrevistas reales.
- La tabla Q dispersa generaliza mal ante patrones no vistos.
- Random Forest no puede representar 'desconocido': la sensibilidad con información parcial codifica ese valor como ausente y no es equivalente a las máscaras del agente.
- Los tiempos de inferencia dependen del equipo y de la carga del sistema.
- No se realizó validación externa con averías confirmadas en talleres.

## 10. Conclusiones

Bajo el protocolo común de 225 casos, Random Forest alcanzó accuracy 0,8933 y F1 macro 0,8933; Q-Learning con revelación parcial alcanzó accuracy 0,6267 y F1 macro 0,6263, con 0,7160 preguntas medias y recompensa media 2,3368. Sin información inicial, el accuracy del agente fue 0,1200.

Estas cifras describen el comportamiento de dos algoritmos sobre un dataset sintético y condiciones simuladas. No demuestran capacidad para diagnosticar vehículos reales ni sustituyen la comprobación mecánica. Como trabajo futuro se requiere validación con registros reales anonimizados y etiquetas confirmadas.
