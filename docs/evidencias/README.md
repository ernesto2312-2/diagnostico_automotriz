# Evidencias ETAPA 8

Esta carpeta contiene evidencias textuales recopiladas durante la auditoría final. No se capturaron capturas PNG porque el entorno de navegador disponible no permitió `browser.screenshot` con pestaña visible en esta sesión; se registran evidencias textuales reales de ejecución.

## Archivos

- `pytest_after_fixes.txt`: salida final de `pytest -q` tras las correcciones documentadas.
- `manifest_check_after_fixes.txt`: salida de `python -m src.data.manifest --check` tras las correcciones.
- `protected_hashes_after.txt`: hashes SHA-256 de dataset, copias raw, modelos y resultados ETAPA 7 tras la auditoría.
- `streamlit_smoke.txt`: evidencia textual del flujo funcional verificado con navegador MCP sobre Streamlit local.
- `clean_env_install.txt`: resultado del intento de instalación en entorno virtual limpio (parcial por timeout).
- `informe_etapa_5_snapshot.md`: copia de referencia del informe ETAPA 5 con la nota histórica añadida en esta etapa.

## Nota

Las evidencias no modifican modelos, dataset ni resultados experimentales. Las correcciones de código realizadas en ETAPA 8 se limitan a manejo de errores/documentación y a un bug de entrada en la comprobación del mecánico.
