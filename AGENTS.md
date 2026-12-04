# Proyecto: Sistema inteligente de diagnóstico automotriz

## 1. Objetivo general

Desarrollar un sistema inteligente de diagnóstico automotriz que permita identificar posibles averías a partir de los síntomas observados en un vehículo.

El sistema tendrá dos modalidades de funcionamiento seleccionables por el usuario:

1. Aprendizaje supervisado mediante Random Forest.
2. Aprendizaje por reforzamiento mediante Q-Learning.

Ambos métodos deben trabajar sobre el mismo problema y utilizar los mismos casos de evaluación, pero conservar sus mecanismos de aprendizaje y funcionamiento propios.

El sistema es un prototipo académico. Sus resultados no deben presentarse como diagnósticos profesionales ni como evidencia de rendimiento real en talleres.

## 2. Tecnologías

Utilizar:

- Python 3.
- Pandas para manipulación de datos.
- NumPy para operaciones numéricas.
- Scikit-learn para Random Forest y métricas.
- Matplotlib y Seaborn para gráficos.
- Streamlit para la interfaz gráfica.
- Pytest para pruebas automatizadas.

Evitar dependencias innecesarias.

## 3. Estructura del proyecto

Organizar el proyecto en módulos independientes:

```text
diagnostico_automotriz/
│
├── AGENTS.md
├── README.md
├── requirements.txt
├── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│
├── models/
│   ├── random_forest/
│   └── q_learning/
│
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   ├── validator.py
│   │   └── preprocessing.py
│   │
│   ├── supervised/
│   │   └── random_forest.py
│   │
│   ├── reinforcement/
│   │   ├── environment.py
│   │   ├── state_encoder.py
│   │   ├── q_learning.py
│   │   └── simulator.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── comparison.py
│   │
│   └── interface/
│       ├── home.py
│       ├── diagnosis.py
│       └── results.py
│
├── tests/
│
└── reports/
```

Se puede adaptar la estructura si el proyecto existente ya contiene archivos útiles, pero se debe conservar la separación de responsabilidades.

## 4. Dataset

El proyecto dispone de una primera versión de un dataset sintético con estas características:

- 1.500 registros.
- 15 clases de averías.
- 30 variables binarias de síntomas.
- 1.500 casos sintéticos.
- 70 % entrenamiento.
- 15 % validación.
- 15 % prueba.
- Semilla de generación: 20261122.

Los síntomas tienen valores:
- 1: síntoma presente.
- 0: síntoma ausente.

La variable objetivo es `diagnosis`.

Las columnas `case_id`, `split` y `data_origin` son metadatos y nunca deben utilizarse como características predictoras.

### Reglas obligatorias

1. Inspeccionar los archivos antes de modificarlos.
2. Verificar que existan las 30 variables de síntomas y las 15 clases.
3. Verificar valores nulos, duplicados y distribución de clases.
4. Utilizar la columna `split` para respetar la partición existente.
5. No permitir que los datos de validación o prueba participen en el entrenamiento.
6. No modificar las etiquetas para mejorar artificialmente los resultados.
7. No inventar asociaciones clínicas sin documentarlas.
8. Conservar la primera versión del dataset.

IMPORTANTE: la primera versión utiliza síntomas ancla muy diferenciados entre clases. Esto puede producir resultados artificialmente elevados. Antes de considerar definitivas las métricas, generar un informe de auditoría que examine el solapamiento entre clases y las limitaciones de la generación sintética.

Los datos deben identificarse siempre como sintéticos.

## 5. Modelo supervisado: Random Forest

Implementar un clasificador RandomForestClassifier de Scikit-learn.

Funcionamiento:

1. Recibir los 30 síntomas.
2. Convertirlos en un vector de características.
3. Enviar el vector al modelo entrenado.
4. Obtener la clase de avería predicha.
5. Mostrar las probabilidades por clase cuando estén disponibles.

Entrenamiento:

- Utilizar exclusivamente el conjunto train.
- Ajustar hiperparámetros utilizando validation.
- Reservar test para la evaluación final.
- Fijar random_state para reproducibilidad.
- Guardar el modelo entrenado.

La interfaz debe mostrar:

- Avería predicha.
- Probabilidad estimada por clase.
- Gráfico de importancia de características.
- Métricas del modelo.

No confundir la importancia de características con una explicación causal del diagnóstico.

## 6. Modelo de aprendizaje por reforzamiento: Q-Learning

Implementar Q-Learning tabular con una tabla Q dispersa (diccionario), sin reservar memoria para todos los estados teóricamente posibles.

El agente debe aprender una estrategia de diagnóstico secuencial.

### 6.1. Estado

El estado contiene dos componentes:

A. Resumen de síntomas.

Agrupar las 30 variables en cinco sistemas:

1. Frenos y ABS.
2. Climatización y refrigeración.
3. Transmisión y rodamiento.
4. Sistema eléctrico y arranque.
5. Motor, alimentación y emisiones.

Para cada grupo, contar los síntomas presentes y discretizar el resultado:

- 0: ningún síntoma presente.
- 1: un síntoma presente.
- 2: dos o más síntomas presentes.

Esto genera una representación compacta de cinco valores.

La asignación de cada síntoma a su grupo debe documentarse y verificarse con el catálogo de síntomas. No crear asociaciones nuevas sin justificación.

B. Historial de pruebas.

Almacenar las pruebas realizadas y sus resultados:

- Identificador de la prueba.
- Resultado positivo o negativo.

El estado completo será la combinación del resumen de síntomas y el historial de pruebas.

### 6.2. Acciones

El agente tendrá 30 acciones posibles:

- 15 pruebas diagnósticas, una por cada avería.
- 15 acciones de diagnóstico final, una por cada avería.

El agente puede seleccionar una prueba, observar su resultado y continuar, o emitir directamente un diagnóstico.

No permitir repetir una prueba ya realizada.

Limitar cada episodio a un máximo de tres pruebas para evitar secuencias interminables.

### 6.3. Entorno simulado

El dataset actual no contiene resultados de pruebas diagnósticas adicionales.

Por tanto, implementar un simulador explícito y documentado que genere esos resultados.

El simulador conoce internamente la avería verdadera, pero el agente nunca puede acceder directamente a ella.

Para una prueba correspondiente a la avería verdadera:

- Probabilidad inicial de resultado positivo: 0,85.

Para una prueba correspondiente a otra avería:

- Probabilidad inicial de falso positivo: 0,10.

Los resultados se generan probabilísticamente.

Estas probabilidades son parámetros experimentales sintéticos, no estadísticas clínicas reales. Deben poder configurarse y quedar documentadas.

Durante la evaluación, el agente solamente recibe los resultados simulados de las pruebas, nunca la etiqueta verdadera.

### 6.4. Recompensas

Utilizar inicialmente:

- Diagnóstico correcto: +10.
- Diagnóstico incorrecto: -10.
- Realizar una prueba: -0,5.

El coste de las pruebas incentiva al agente a no solicitar pruebas innecesarias.

Si alcanza el límite de tres pruebas, debe seleccionar un diagnóstico final.

### 6.5. Actualización Q

Implementar la ecuación:

Q(s,a) = Q(s,a) + α [r + γ max Q(s',a') - Q(s,a)]

Utilizar como configuración inicial:

- Learning rate (α): 0,1.
- Discount factor (γ): 0,95.
- Epsilon inicial: 1,0.
- Epsilon mínimo: 0,05.
- Decaimiento de epsilon: configurable.
- Episodios iniciales: 100 por cada caso de entrenamiento, ajustables mediante validación.

La selección de acciones debe combinar exploración y explotación:

- Exploración: elegir una acción aleatoria permitida.
- Explotación: elegir la acción con mayor valor Q.

No permitir acciones inválidas.

### 6.6. Entrenamiento

Cada episodio representa un caso de diagnóstico.

El procedimiento será:

1. Seleccionar un caso de entrenamiento.
2. Inicializar el estado.
3. Elegir una acción.
4. Si es una prueba, obtener el resultado del simulador.
5. Actualizar el estado.
6. Calcular la recompensa.
7. Actualizar la tabla Q.
8. Repetir hasta emitir un diagnóstico.
9. Registrar recompensa y número de pruebas.

El agente debe aprender exclusivamente con casos de entrenamiento.

Utilizar validación para ajustar parámetros y reservar test para la evaluación final.

Guardar la tabla Q y los parámetros necesarios para reproducir el entrenamiento.

### 6.7. Evaluación y funcionamiento

En evaluación, el agente debe utilizar una política sin exploración aleatoria (epsilon = 0).

No debe actualizar sus valores Q durante la prueba.

En la interfaz, cuando el agente solicite una prueba, mostrar al usuario cuál debe realizar y permitir introducir el resultado.

Las opciones serán:

- Positivo.
- Negativo.

El agente actualizará su estado y decidirá si necesita otra prueba o si puede emitir un diagnóstico.

La interfaz debe distinguir claramente este modo interactivo del entorno simulado utilizado durante el entrenamiento.

No presentar resultados simulados como resultados de pruebas físicas reales.

## 7. Evaluación de ambos métodos

Evaluar ambos modelos utilizando exactamente los mismos casos del conjunto test.

Métricas para Random Forest:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Matriz de confusión.

Métricas para Q-Learning:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Matriz de confusión.
- Recompensa media.
- Cantidad media de pruebas por episodio.
- Evolución de la recompensa durante el entrenamiento.

Utilizar promedios macro para Precision, Recall y F1-score, debido a que interesa evaluar todas las clases.

Para Q-Learning, ejecutar varias evaluaciones con semillas controladas y reportar la variabilidad de los resultados cuando corresponda.

No actualizar el modelo con datos del conjunto test.

No comparar únicamente Accuracy. Explicar que los algoritmos tienen mecanismos diferentes.

## 8. Interfaz gráfica

Crear una aplicación Streamlit en español.

La aplicación debe incluir:

### Inicio
- Nombre del proyecto.
- Descripción breve.
- Explicación de los dos métodos.

### Diagnóstico
- Formulario con los 30 síntomas.
- Selector de modalidad:
  - Random Forest.
  - Q-Learning.

Si se selecciona Random Forest:
- Ejecutar el clasificador.
- Mostrar la avería estimada y sus probabilidades.

Si se selecciona Q-Learning:
- Iniciar el proceso secuencial.
- Mostrar la prueba recomendada.
- Solicitar el resultado.
- Actualizar el estado.
- Permitir continuar hasta el diagnóstico final.

### Evaluación
- Comparación de métricas.
- Matrices de confusión.
- Gráficos de entrenamiento.
- Recompensa media.
- Número de pruebas realizadas.

### Información
- Descripción de los algoritmos.
- Procedencia del dataset.
- Metodología.
- Limitaciones del prototipo.

Diseñar una interfaz sencilla, clara y académica.

## 9. Calidad del código

Requisitos obligatorios:

- Separación entre interfaz, datos, modelos y evaluación.
- Funciones con responsabilidades concretas.
- Nombres descriptivos.
- Comentarios donde sean necesarios.
- Control de excepciones.
- Validación de entradas.
- Reproducibilidad mediante semillas.
- Pruebas automatizadas.
- No duplicar lógica entre módulos.
- No utilizar etiquetas verdaderas en las características de entrada.
- No introducir fugas de información entre entrenamiento y evaluación.

## 10. Documentación

Crear un README.md que explique:

1. Problema que resuelve el proyecto.
2. Objetivo general y objetivos específicos.
3. Tecnologías utilizadas.
4. Arquitectura.
5. Dataset y procedencia.
6. Fundamentos de Random Forest.
7. Fundamentos de Q-Learning.
8. Funcionamiento de cada modalidad.
9. Métricas utilizadas.
10. Limitaciones.
11. Instalación y ejecución.

Documentar específicamente que el simulador de pruebas de Q-Learning es sintético y que sus probabilidades son hipótesis experimentales.

## 11. Restricciones metodológicas

- No convertir Q-Learning en un clasificador supervisado disfrazado.
- No proporcionar la avería verdadera directamente al agente.
- No entrenar con el conjunto test.
- No utilizar case_id como característica.
- No afirmar que los datos sintéticos representan averías reales.
- No ocultar limitaciones metodológicas.
- No optimizar artificialmente las métricas.
- No modificar la metodología sin documentar los cambios.

## 12. Forma de trabajo

Desarrollar el proyecto por etapas.

ETAPA 1:
Auditar los archivos y el dataset. Entregar un informe antes de modificar los datos.

ETAPA 2:
Crear la estructura del proyecto y los módulos de procesamiento de datos.

ETAPA 3:
Implementar y probar Random Forest.

ETAPA 4:
Implementar el entorno simulado, el codificador de estados y Q-Learning.

ETAPA 5:
Entrenar y evaluar ambos modelos.

ETAPA 6:
Desarrollar la interfaz Streamlit.

ETAPA 7:
Realizar pruebas integrales y completar la documentación.

Al terminar cada etapa:

- Indicar qué archivos se crearon o modificaron.
- Explicar qué se implementó.
- Ejecutar las pruebas correspondientes.
- Informar de los errores encontrados.
- Esperar autorización antes de avanzar a la siguiente etapa.

No implementar todo de una vez sin verificar cada componente.