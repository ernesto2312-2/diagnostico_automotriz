# Auditoría final — ETAPA 8

## 1. Resumen de la auditoría

Se realizó una auditoría técnica integral del proyecto `diagnostico_automotriz` sin modificar dataset, modelos entrenados, tabla Q, hiperparámetros aprendidos ni resultados experimentales de la ETAPA 7. Se revisaron estructura, documentación, integración de Random Forest y Q-Learning, flujo funcional de la interfaz Streamlit, artefactos de evaluación, pruebas automatizadas y reproducibilidad. 

Se aplicaron correcciones mínimas y justificadas en documentación, manejo de errores de interfaz y un bug de entrada en la comprobación del mecánico. No se reentrenaron modelos, no se recalcularon métricas y no se modificaron artefactos protegidos.

## 2. Estructura revisada

### Estado general
- Estructura principal presente: `data/`, `docs/`, `models/`, `reports/`, `src/`, `tests/`, `README.md`, `requirements.txt`, `AGENTS.md`.
- Separación por responsabilidades mayormente clara: datos (`src/data`), supervisado (`src/supervised`), refuerzo (`src/reinforcement`), evaluación (`src/evaluation`), interfaz (`src/interface`), pruebas (`tests`).
- Los archivos originales de dataset/catálogos permanecen en raíz y en `data/raw/`; el manifiesto confirma coincidencia.
- Existen artefactos de etapas previas en raíz (`*.json` de etapas, `metodologia_y_limitaciones.md`, `generar_dataset.py`, catálogos/dataset duplicados en raíz). No se eliminaron por no ser necesarios para la auditoría y por restricción de no eliminar sin justificación.

### Hallazgos de estructura
- **Menor**: `AGENTS.md` sugiere `app.py` en raíz; la implementación real usa `src/interface/app.py` y el README lo documenta correctamente. No se movió para evitar cambios innecesarios.
- **Menor**: hay archivos históricos/auxiliares en raíz; conviene revisar en una etapa de empaquetado qué debe entrar en la entrega final, sin borrar originales.
- **Observación**: `.gitignore` existe pero el repositorio no tiene commits y casi todo está sin seguimiento; no se encontraron credenciales evidentes en los archivos auditados.

## 3. Estado de integración de Random Forest

### Verificaciones
- Carga del modelo: `src/interface/services/model_service.py` usa `load_model()` con caché; `src/supervised/random_forest.py` carga con `joblib.load()`.
- Correspondencia de columnas/clases: verificada por lectura contra `models/random_forest/metadata.json`, `random_forest.joblib`, catálogos y `feature_names_in_/classes_`. Coinciden 30 columnas (`s01_a`...`s15_b`) y 15 clases en el mismo orden.
- Exclusión de metadatos: `case_id`, `split`, `data_origin`, `diagnosis` bloqueados por catálogos/validación.
- Conversión de entrada: formulario genera selección de variables canónicas; `build_feature_frame()` construye vector binario de 30 posiciones.
- Etiquetas visibles: se usan nombres de clase del catálogo/modelo, consistentes.
- Entradas inválidas: formulario vacío muestra error.

### Problemas encontrados/corregidos
- **Importante (corregido)**: la página de diagnóstico no capturaba `OSError` al cargar catálogos/modelo RF; podía fallar sin mensaje controlado. Se amplió manejo de errores en `src/interface/pages/diagnosis.py`.
- **Importante (corregido)**: la pantalla de resultado podía fallar al cargar catálogos/modelo para importancias. Se añadió manejo de errores en `src/interface/components/diagnosis_result.py`.
- **Observación**: la interfaz valida columnas/clases contra catálogos; no valida `models/random_forest/metadata.json` explícitamente. Actualmente no hay desincronización.

## 4. Estado de integración de Q-Learning

### Verificaciones
- Carga de tabla Q: `load_agent()` lee `models/q_learning/agent.json`; la sesión interactiva no llama `update()` ni guarda el agente.
- Política interactiva: usa `select_action(..., training=False, rng=...)` (epsilon=0 en inferencia).
- Máscaras: `known_mask` y `positive_mask` se actualizan en `InteractiveDiagnosticEnvironment`; no se repiten preguntas conocidas.
- Límite de preguntas: el artefacto guardado usa `max_questions=10`, `question_cost=-0.2`; la interfaz respeta metadatos del agente.
- Diagnóstico final: la entrevista emite un único prediagnóstico al finalizar.
- Estados desconocidos: caen a valores Q 0.0 por diseño de tabla dispersa; la ejecución no se rompe, pero la decisión puede ser menos fundamentada.

### Problemas encontrados/no corregidos
- **Importante (documentado, no corregido en código)**: el modo interactivo inicia con `known_mask=0, positive_mask=0`, mientras entrenamiento/evaluación revelan inicialmente una fracción de síntomas presentes. Cambiarlo afectaría el comportamiento/protocolo; se documentó en README limitación 22.
- **Importante (documentado)**: el agente guardado difiere del diseño original AGENTS (preguntas por síntomas observables, 10 preguntas, coste -0.2, sin simulador 0.85/0.10). Ya estaba documentado; se reforzó la nota histórica.
- **Menor**: la UI no muestra recompensa media ni número medio de preguntas de Q-Learning desde `metrics_summary.json`; la información existe en artefactos.

## 5. Resultados de las pruebas funcionales

Prueba funcional manual/smoke sobre Streamlit local (`http://localhost:8517`, MCP browser, evidencia textual):

| Caso | Resultado | Observación |
|---|---|---|
| Carga de inicio | OK | Título, advertencia académica/sintética y navegación visible. |
| Navegación a Diagnóstico | OK | Selector RF/Q-Learning visible. |
| RF sin síntomas | OK | Muestra "Seleccione al menos un síntoma antes de continuar." |
| RF caso válido (s09_a, s09_b) | OK | Prediagnóstico `Catalytic Converter`, sistema emisiones, advertencia orientativa. |
| Q-Learning flujo guiado (respuestas reales) | OK | Preguntas progresivas, contador, finalización y prediagnóstico emitido. |
| Q-Learning caso ABS guiado | OK | `ABS Wheel Speed Sensor` tras 2 preguntas; flujo completado. |
| Evaluación | OK | Carga resumen histórico y 4 gráficos existentes. |
| Información | OK | Explica algoritmos, datos sintéticos y limitaciones. |

Limitación de evidencia: no fue posible capturar PNG con `browser.screenshot` por restricción de pestaña visible en el entorno MCP; se guardó evidencia textual en `docs/evidencias/streamlit_smoke.txt`.

## 6. Resultados de las pruebas automatizadas

Ejecuciones reales:

| Comando | Resultado | Evidencia |
|---|---:|---|
| `.venv\Scripts\python.exe -m pytest -q` (antes de correcciones) | 210 passed, 1 warning no bloqueante | salida consola ETAPA 8 |
| `.venv\Scripts\python.exe -m src.data.manifest --check` (antes de correcciones) | ok=true, 0 errores, 0 warnings | salida consola ETAPA 8 |
| `.venv\Scripts\python.exe -m pytest -q` (tras correcciones) | 210 passed, 1 warning no bloqueante | `docs/evidencias/pytest_after_fixes.txt` |
| `.venv\Scripts\python.exe -m src.data.manifest --check` (tras correcciones) | ok=true, 0 errores, 0 warnings | `docs/evidencias/manifest_check_after_fixes.txt` |

Warning observado: `PytestUnknownMarkWarning: Unknown pytest.mark.timeout` en `tests/test_stage7_experiments.py:436` (no bloqueante, ya existente).

## 7. Verificación de reproducibilidad

### Entorno existente del proyecto
- Python: 3.14.8.
- Dependencias instaladas en `.venv`: pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, joblib 1.6.0, matplotlib 3.11.2, seaborn 0.13.2, streamlit 1.67.0, pytest 9.2.0.
- `pytest -q` y `manifest --check` pasaron en `.venv`.

### Prueba aislada (entorno limpio)
- Se intentó crear venv limpio en `%TEMP%\diag_etapa8_clean` e instalar `requirements.txt`.
- **Resultado: parcial/no completado por timeout** (600s) durante instalación; no se completó la verificación de imports en el entorno limpio.
- Evidencia: `docs/evidencias/clean_env_install.txt`.

### Conclusión de reproducibilidad
- **Parcialmente verificada**. El proyecto es ejecutable y comprobado en el entorno `.venv` existente; la instalación desde cero no quedó completamente demostrada en esta sesión por límite de tiempo de instalación.

## 8. Estado de la documentación

### Revisiones realizadas
- README: corregido error de F1 (14,12 -> 14,02 pp), corregido árbol `reports/` para que `stage7` sea hermano de `comparison`, corregido "siete gráficos" -> "seis gráficos", añadido `joblib` en verificación/versions, aclarado límite histórico de 3 pruebas, añadida limitación 22 sobre estado inicial interactivo Q-Learning, añadida nota de cierre ETAPA 8.
- `docs/evaluacion_experimental.md`: aclarada lista de clases más predichas con empate; reformulada frase causal no respaldada sobre confusiones.
- `docs/justificacion_dataset_sintetico.md`: aclarado formato `CASE-XX-NNN`.
- `reports/comparison/informe_etapa_5.md`: añadida nota de estado histórico (ETAPA 5 superada por ETAPAS 6 y 7); se conserva como registro.
- `requirements.txt`: añadido `joblib==1.6.0` porque el código lo importa directamente.

### Hallazgos documentales no corregidos
- **Observación**: `AGENTS.md` conserva el diseño original de Q-Learning (3 pruebas, 15 pruebas diagnósticas, 0.85/0.10); el README ya documenta la desviación del agente guardado. No se modificó `AGENTS.md` por ser especificación base; se recomienda tratarlo como histórico con nota explícita en una etapa autorizada.

## 9. Evidencias generadas

En `docs/evidencias/`:
- `README.md` — índice de evidencias.
- `pytest_after_fixes.txt` — pytest tras correcciones.
- `manifest_check_after_fixes.txt` — manifest tras correcciones.
- `protected_hashes_after.txt` — hashes SHA-256 de archivos protegidos/clave.
- `streamlit_smoke.txt` — smoke test funcional textual.
- `clean_env_install.txt` — resultado del intento de instalación limpia.
- `informe_etapa_5_snapshot.md` — copia de referencia del informe ETAPA 5.

Faltante: capturas PNG de UI (limitación de herramienta de navegador en esta sesión).

## 10. Problemas encontrados

### Críticos
- Ninguno bloqueante tras las correcciones aplicadas.

### Importantes
1. **RF/Q UI: manejo incompleto de errores de carga** en diagnóstico/resultado (podía terminar en excepción ante falta/corrupción de artefactos). **Corregido**.
2. **Bug de entrada en comprobación del mecánico**: al seleccionar "Es otra avería" y usar texto libre con placeholder seleccionado, podía registrarse el placeholder. **Corregido**.
3. **Reproducibilidad en entorno limpio no completada** por timeout de instalación. **Pendiente**.
4. **Desviación de protocolo interactivo Q-Learning**: estado inicial interactivo sin revelación parcial difiere de entrenamiento/evaluación. **Documentado, no corregido**.

### Menores
1. Error numérico en README (F1 14,12 -> 14,02). **Corregido**.
2. Árbol de `reports/` mal anidado y conteo de gráficos incorrecto en README. **Corregido**.
3. `joblib` usado directamente pero ausente en `requirements.txt`. **Corregido**.
4. `informe_etapa_5.md` con estado obsoleto no marcado como histórico. **Corregido**.
5. `docs/evaluacion_experimental.md` contenía afirmación causal no respaldada y lista de clases más predichas incompleta por empate. **Corregido**.
6. UI de evaluación no muestra `mean_reward`/`mean_questions` de Q-Learning aunque existen en `metrics_summary.json`. **Pendiente**.

### Observaciones
1. `AGENTS.md` describe diseño Q-Learning original; el agente guardado implementa diseño ETAPA 4. Diferencia ya documentada en README.
2. No se pudieron obtener capturas PNG automatizadas; se recomienda capturarlas manualmente en Windows con la app en ejecución.
3. El warning `pytest.mark.timeout` no está registrado; no bloquea la suite.

## 11. Correcciones realizadas

- `requirements.txt`: añadido `joblib==1.6.0`.
- `README.md`: correcciones documentales y nota de ETAPA 8/limitación 22.
- `docs/evaluacion_experimental.md`: correcciones de precisión textual.
- `docs/justificacion_dataset_sintetico.md`: aclaración de formato `case_id`.
- `reports/comparison/informe_etapa_5.md`: nota histórica.
- `src/interface/pages/diagnosis.py`: manejo de `OSError/ValueError/KeyError/TypeError` al cargar catálogos y predecir RF.
- `src/interface/components/diagnosis_result.py`: manejo de errores al cargar catálogos/modelo; corrección del registro de "otra avería" usando texto libre cuando corresponde.

No se modificaron: dataset, catálogos, manifiesto, modelos, tabla Q, hiperparámetros, resultados ETAPA 7, artefactos de reports/stage7.

## 12. Problemas pendientes

1. Completar prueba de instalación/ejecución en entorno limpio con tiempo suficiente (instalación completa de `requirements.txt` y smoke test).
2. Capturar evidencias PNG reales de la UI (inicio, diagnóstico RF, diagnóstico Q-Learning, resultado, evaluación).
3. Decidir si se documenta explícitamente en UI la diferencia de estado inicial interactivo Q-Learning y el límite/coste real del artefacto guardado.
4. Opcional: mostrar `mean_reward` y `mean_questions` en la página de evaluación leyendo `metrics_summary.json`.
5. Opcional: validar `models/random_forest/metadata.json` contra el artefacto cargado en servicio de interfaz.

## 13. Archivos creados o modificados

### Creados
- `docs/auditoria_final.md`
- `docs/evidencias/README.md`
- `docs/evidencias/pytest_after_fixes.txt`
- `docs/evidencias/manifest_check_after_fixes.txt`
- `docs/evidencias/protected_hashes_after.txt`
- `docs/evidencias/streamlit_smoke.txt`
- `docs/evidencias/clean_env_install.txt`
- `docs/evidencias/informe_etapa_5_snapshot.md`

### Modificados
- `requirements.txt`
- `README.md`
- `docs/evaluacion_experimental.md`
- `docs/justificacion_dataset_sintetico.md`
- `reports/comparison/informe_etapa_5.md`
- `src/interface/pages/diagnosis.py`
- `src/interface/components/diagnosis_result.py`

## 14. Verificación de integridad de los archivos protegidos

Hashes SHA-256 verificados antes y después de las correcciones (sin cambios):

| Archivo | SHA-256 |
|---|---|
| `dataset_diagnostico_1500.csv` | `7734F7805027381444CDF2DCC4405B4B88DC8E39C80C0914F3B97D6944CEA91B` |
| `data/raw/dataset_diagnostico_1500.csv` | `7734F7805027381444CDF2DCC4405B4B88DC8E39C80C0914F3B97D6944CEA91B` |
| `models/random_forest/random_forest.joblib` | `6D556219E4637758EB077A314AB7E2A00DC9664FAFC0588F2197DC5CFA30B18E` |
| `models/q_learning/agent.json` | `015E3411B4A3B7A0C462BDE2865170FDEB22CE1994340359A718A035E2686FBF` |
| `models/q_learning/hyperparameters.json` | `805AE632346D9DCB7B9F2188FF00C52AE79C32F0B1A77B2D01747003103C4118` |
| `models/q_learning/metadata.json` | `567353ABF842DD8FE989892B4C778A210BD3D45267746E0EFEC59C8FF3AB05A8` |
| `models/random_forest/metadata.json` | `275F89B91BF7AD408A7F0F7804AAB2F653AB554FDDD52D4B5FF38CD11ABE4D61` |
| `reports/stage7/rf_results.json` | `7084D903F572AF14BD260B79E4F1FBE4EB9C9AD9DEA1C5FDCE7A6495CBA51531` |
| `reports/stage7/ql_results.json` | `59EE6E7BB6B8B9234E853E7ED38E5E1F9A7593ADF5DF09B8DFAB5CA516DE3FD1` |
| `reports/stage7/comparison_results.json` | `D9DCB63267A1F005667ABC99DE9667B1BCC83D1A5F3D419EF5C83E69405AEDD6` |

Además, `manifest --check` reportó `ok=true` tras las correcciones.

## 15. Evaluación final del estado de preparación para la entrega

**Estado: CASI LISTO, con pendientes menores de reproducibilidad/evidencia visual.**

- El código integra RF y Q-Learning, las pruebas automatizadas pasan (210/210) y el manifiesto valida.
- Los artefactos protegidos permanecen intactos.
- La documentación fue corregida en puntos concretos de consistencia.
- Pendientes para cierre completo de entrega: finalizar instalación en entorno limpio, capturar evidencias PNG reales y, opcionalmente, mejorar visibilidad de métricas complementarias Q-Learning en UI.
