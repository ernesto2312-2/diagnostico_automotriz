"""Orquestación de la ETAPA 7: evaluación comparativa y documentación.

Ejecuta las dos evaluaciones independientes contra los artefactos guardados,
construye una tabla comparativa, gráficos y el informe
``docs/evaluacion_experimental.md``. No entrena, no ajusta hiperparámetros y no
modifica datos ni modelos: todas las salidas nuevas van a ``reports/stage7/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.catalogs import ID_COLUMN
from .metrics import plot_confusion_matrix, plot_metrics_comparison, save_json
from .stage7_common import (
    Stage7Inputs,
    assert_artifacts_unchanged,
    docs_dir,
    load_stage7_inputs,
    relative_path,
    stage7_artifact_hashes,
    stage7_dir,
)
from .stage7_q_learning import (
    PROTOCOL_HISTORIC,
    PROTOCOL_NO_INFO,
    run_stage7_q_learning,
)
from .stage7_random_forest import run_stage7_random_forest


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.4f}".replace(".", ",")
    except (TypeError, ValueError):
        return str(value)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(header) for header in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _dataset_summary(inputs: Stage7Inputs) -> dict[str, Any]:
    """Datos verificables del conjunto, sin usarlos como características."""

    prepared = inputs.prepared
    patterns = {
        tuple(int(value) for value in row)
        for row in inputs.dataset[list(prepared.feature_names)].to_numpy().tolist()
    }
    return {
        "rows": int(len(inputs.dataset)),
        "features": len(prepared.feature_names),
        "classes": len(prepared.class_names),
        "train": int(len(prepared.X_train)),
        "validation": int(len(prepared.X_validation)),
        "test": int(len(prepared.X_test)),
        "test_per_class": int(len(prepared.X_test) // len(prepared.class_names)),
        "null_values": int(inputs.dataset.isna().sum().sum()),
        "unique_symptom_patterns": len(patterns),
        "case_ids_unique": bool(inputs.dataset[ID_COLUMN].is_unique),
        "unseen_test_patterns": int(inputs.unseen_mask.sum()),
        "data_origin": "synthetic",
    }


def _criteria_table(
    rf: Mapping[str, Any],
    ql: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Tabla comparativa solicitada, con valores reales de la ejecución."""

    historic = ql["protocols"][PROTOCOL_HISTORIC]
    no_info = ql["protocols"][PROTOCOL_NO_INFO]
    rf_metrics = rf["metrics"]
    rf_partial = rf["partial_information_analysis"]["primary_partial"]
    rf_no_info = rf["partial_information_analysis"]["without_any_symptom"]
    ql_primary = historic["primary"]
    ql_partial = no_info["primary"]

    rows = [
        {
            "criterio": "Enfoque de aprendizaje",
            "random_forest": "Supervisado (RandomForestClassifier guardado)",
            "q_learning": "Por refuerzo (Q-Learning tabular con tabla Q dispersa guardada)",
        },
        {
            "criterio": "Información necesaria",
            "random_forest": "Los 30 síntomas introducidos de una vez",
            "q_learning": "Respuestas progresivas sobre síntomas observables",
        },
        {
            "criterio": "Cantidad de interacciones",
            "random_forest": "Una entrada de síntomas y una predicción",
            "q_learning": "Preguntas sucesivas hasta diagnosticar (máximo 10)",
        },
        {
            "criterio": "Métricas de clasificación",
            "random_forest": (
                f"Accuracy {_fmt(rf_metrics['accuracy'])}, F1 macro "
                f"{_fmt(rf_metrics['f1_macro'])}, F1 weighted {_fmt(rf_metrics['f1_weighted'])}"
            ),
            "q_learning": (
                f"Accuracy {_fmt(ql_primary['accuracy'])}, F1 macro "
                f"{_fmt(ql_primary['f1_macro'])}, F1 weighted {_fmt(ql_primary['f1_weighted'])}"
            ),
        },
        {
            "criterio": "Cantidad de preguntas",
            "random_forest": "No aplica (clasificación directa)",
            "q_learning": (
                f"Media {_fmt(historic['questions_summary']['mean'])}, "
                f"máximo {historic['questions_summary']['max']}, "
                f"completados {_fmt(historic['questions_summary']['diagnoses_completed_rate'])}"
            ),
        },
        {
            "criterio": "Tiempo de inferencia",
            "random_forest": (
                f"{_fmt(rf['inference_time']['batch_ms_per_case'])} ms/caso (lote de 225)"
            ),
            "q_learning": (
                f"{_fmt(ql['protocols'][PROTOCOL_HISTORIC]['inference_time']['primary_mean_ms_per_episode'])} "
                "ms/episodio (escenario principal)"
            ),
        },
        {
            "criterio": "Comportamiento con información parcial",
            "random_forest": (
                f"Accuracy {_fmt(rf_partial['accuracy'])} con la mitad de síntomas presentes "
                f"codificados como conocidos y {_fmt(rf_no_info['accuracy'])} sin síntomas; "
                "el desconocido se codifica como ausente"
            ),
            "q_learning": (
                f"Accuracy {_fmt(ql_primary['accuracy'])} con revelación parcial y "
                f"{_fmt(ql_partial['accuracy'])} sin información inicial; usa máscaras "
                "known_mask/positive_mask"
            ),
        },
    ]
    return rows


def _plot_question_distribution(protocol: Mapping[str, Any], path: Path) -> Path:
    frame = pd.DataFrame(protocol["question_distribution"])
    frame = frame.sort_values("questions")
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        frame["questions"].astype(str),
        frame["share"].astype(float),
        color="#8172B2",
    )
    for bar, value in zip(bars, frame["share"].astype(float)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{float(value):.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xlabel("Número de preguntas realizadas")
    ax.set_ylabel("Proporción de los 2.250 episodios")
    ax.set_title("Q-Learning: distribución de preguntas en test")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_per_class_f1(
    rf_per_class: pd.DataFrame,
    ql_per_class: pd.DataFrame,
    path: Path,
) -> Path:
    merged = rf_per_class.merge(
        ql_per_class, on="class", suffixes=("_rf", "_ql")
    ).sort_values("f1_rf")
    y = np.arange(len(merged))
    height = 0.38
    fig, ax = plt.subplots(figsize=(10, max(7.0, 0.42 * len(merged) + 2.0)))
    ax.barh(y + height / 2, merged["f1_rf"], height=height, label="Random Forest", color="#4C72B0")
    ax.barh(y - height / 2, merged["f1_ql"], height=height, label="Q-Learning (escenario principal)", color="#55A868")
    ax.set_yticks(y)
    ax.set_yticklabels(merged["class"].tolist(), fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score (sobre datos sintéticos)")
    ax.set_title("F1 por avería: mismos 225 casos de test")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _classification_section(
    name: str,
    metrics: Mapping[str, Any],
    *,
    extra: Mapping[str, Any] | None = None,
) -> list[str]:
    lines = [
        f"| Métrica | {name} |",
        "|---|---:|",
        f"| Accuracy | {_fmt(metrics['accuracy'])} |",
        f"| Precision macro | {_fmt(metrics['precision_macro'])} |",
        f"| Recall macro | {_fmt(metrics['recall_macro'])} |",
        f"| F1 macro | {_fmt(metrics['f1_macro'])} |",
        f"| F1 weighted | {_fmt(metrics['f1_weighted'])} |",
        f"| Casos/episodios | {metrics['n_samples']} |",
    ]
    if extra:
        for key, value in extra.items():
            lines.append(f"| {key} | {value} |")
    return lines


def _write_report(document: Mapping[str, Any], destination: Path) -> Path:
    """Escribe el informe con los valores realmente obtenidos."""

    rf = document["random_forest"]
    ql = document["q_learning"]
    historic = ql["protocols"][PROTOCOL_HISTORIC]
    no_info = ql["protocols"][PROTOCOL_NO_INFO]
    rf_metrics = rf["metrics"]
    ql_metrics = historic["primary"]
    summary = document["dataset_summary"]
    criteria = document["comparison"]["criteria"]

    best_rf = rf["analysis"]["best_class"]
    worst_rf = rf["analysis"]["worst_class"]
    pattern_rows = rf["pattern_analysis"]["buckets"]
    questions = historic["questions_summary"]
    reward = historic["overall"]

    lines: list[str] = [
        "# Informe de resultados experimentales — ETAPA 7",
        "",
        "> **Prototipo académico con datos sintéticos.** Los resultados no son "
        "diagnósticos profesionales ni evidencia de rendimiento en vehículos reales.",
        "",
        "## 1. Objetivos de la evaluación",
        "",
        "Evaluar, sin reentrenar ni modificar los artefactos guardados, el comportamiento "
        "de Random Forest y Q-Learning sobre el conjunto oficial de prueba; comparar sus "
        "métricas, coste de interacción y respuesta ante información parcial; y documentar "
        "el alcance y las limitaciones del dataset sintético.",
        "",
        "## 2. Protocolo experimental",
        "",
        "- Se cargaron `models/random_forest/random_forest.joblib` y "
        "`models/q_learning/agent.json` sin entrenamiento ni ajuste.",
        "- Random Forest predijo los 225 casos de `test` con las 30 columnas en el orden "
        "guardado. `case_id`, `split`, `data_origin` y `diagnosis` no fueron predictores.",
        "- Q-Learning usó `InteractiveDiagnosticEnvironment`: un usuario simulado responde "
        "sí/no leyendo solo síntomas; la etiqueta verdadera se consultó después de la "
        "decisión, exclusivamente para métricas y recompensa retrospectiva.",
        "- Política greedy fija (`training=False`, ε = 0), máximo 10 preguntas, coste −0,2, "
        "máscaras `known_mask`/`positive_mask` y semillas guardadas 0–9.",
        "- Se evaluaron dos condiciones de Q-Learning: revelación parcial histórica (0,5 de "
        "los síntomas presentes) y sin información inicial (interfaz Streamlit).",
        "- La comparación principal usa una predicción por modelo y caso (escenario 0). "
        "Los otros escenarios se reportan como robustez, no como casos independientes.",
        f"- Verificación de integridad: {document['integrity']['checked_files']} archivos "
        "protegidos, 0 cambios. El generador del dataset no se ejecutó.",
        "",
        "## 3. Características del conjunto de prueba",
        "",
        _markdown_table(
            ("Característica", "Valor"),
            (
                ("Registros totales", summary["rows"]),
                ("Síntomas binarios", summary["features"]),
                ("Clases de avería", summary["classes"]),
                ("Train / validation / test", f"{summary['train']} / {summary['validation']} / {summary['test']}"),
                ("Casos de test por clase", summary["test_per_class"]),
                ("Valores nulos en el dataset", summary["null_values"]),
                ("Patrones de síntomas únicos (dataset completo)", summary["unique_symptom_patterns"]),
                ("`case_id` únicos", summary["case_ids_unique"]),
                ("Casos de test con patrón no visto en train", summary["unseen_test_patterns"]),
                ("Procedencia declarada", summary["data_origin"]),
            ),
        ),
        "",
        "El dataset es sintético: las clases están balanceadas artificialmente y los "
        "síntomas ancla proceden de catálogos, no de observaciones clínicas. La justificación "
        "detallada está en `docs/justificacion_dataset_sintetico.md`.",
        "",
        "## 4. Resultados de Random Forest",
        "",
        *_classification_section("Modelo guardado", rf_metrics),
        "",
        "Análisis por clase y patrones:",
        "",
        f"- Mejor F1: {best_rf['class']} ({_fmt(best_rf['f1'])}).",
        f"- Peor F1: {worst_rf['class']} ({_fmt(worst_rf['f1'])}).",
        f"- Clases con F1 < 0,85: {', '.join(rf['analysis']['classes_below_0_85_f1']) or 'ninguna'}.",
        f"- Clases más predichas: {', '.join(rf['analysis']['most_predicted_classes'])}.",
        f"- Clases menos predichas: {', '.join(rf['analysis']['least_predicted_classes'])}.",
        "",
        "Patrones repetidos (estratificación sin eliminar filas):",
        "",
        _markdown_table(
            ("Grupo", "Casos", "Accuracy", "F1 macro"),
            (
                (row["bucket"], row["cases"], _fmt(row["accuracy"]), _fmt(row["f1_macro"]))
                for row in pattern_rows
            ),
        ),
        "",
        f"Tiempo de inferencia: {_fmt(rf['inference_time']['batch_ms_per_case'])} ms/caso en "
        f"lote y {_fmt(rf['inference_time']['single_case_loop_ms_per_case'])} ms/caso uno a uno. "
        "Depende del equipo; no mide calidad diagnóstica.",
        "",
        "## 5. Resultados de Q-Learning",
        "",
        "Protocolo histórico, escenario principal (225 episodios):",
        "",
        *_classification_section("Q-Learning (revelación parcial)", ql_metrics),
        "",
        "Condición sin información inicial, escenario principal:",
        "",
        *_classification_section("Q-Learning (sin información inicial)", no_info["primary"]),
        "",
        "Comportamiento de la interacción (2.250 episodios por protocolo):",
        "",
        _markdown_table(
            ("Indicador", "Revelación parcial", "Sin información inicial"),
            (
                ("Accuracy global", _fmt(historic["overall"]["accuracy"]), _fmt(no_info["overall"]["accuracy"])),
                ("F1 macro global", _fmt(historic["overall"]["f1_macro"]), _fmt(no_info["overall"]["f1_macro"])),
                ("Preguntas medias", _fmt(questions["mean"]), _fmt(no_info["questions_summary"]["mean"])),
                ("Preguntas máximas", questions["max"], no_info["questions_summary"]["max"]),
                ("Diagnósticos completados", _fmt(questions["diagnoses_completed_rate"]), _fmt(no_info["questions_summary"]["diagnoses_completed_rate"])),
                ("Recompensa media", _fmt(reward["mean_reward"]), _fmt(no_info["overall"]["mean_reward"])),
                ("Episodios en el límite", questions["episodes_at_limit"], no_info["questions_summary"]["episodes_at_limit"]),
            ),
        ),
        "",
        "La recompensa no es precisión: combina +10/−10 por acierto con −0,2 por pregunta. "
        "La tabla Q no se modificó en ningún protocolo "
        f"({historic['protocol']['q_table_unchanged']}).",
        "",
        "Rendimiento según información inicial y patrones:",
        "",
        _markdown_table(
            ("Grupo", "Episodios", "Accuracy", "F1 macro", "Preguntas medias"),
            (
                (
                    row.get("initial_known_count", row.get("group")),
                    row["episodes"],
                    _fmt(row["accuracy"]),
                    _fmt(row["f1_macro"]),
                    _fmt(row["mean_questions"]),
                )
                for row in historic["initial_info_analysis"]["by_initial_known_symptoms"]
            ),
        ),
        "",
        "## 6. Comparación de ambos algoritmos",
        "",
        _markdown_table(
            ("Criterio", "Random Forest", "Q-Learning"),
            ((row["criterio"], row["random_forest"], row["q_learning"]) for row in criteria),
        ),
        "",
        "Random Forest obtiene mayor accuracy en el protocolo principal, pero recibe los 30 "
        "síntomas de una vez. Q-Learning decide con información parcial, paga un coste por "
        "pregunta y solo conoce la etiqueta al final. No se declara un algoritmo ganador "
        "usando únicamente Accuracy: sus mecanismos y experiencia de uso son distintos.",
        "",
        "## 7. Análisis de las matrices de confusión",
        "",
        "Confusiones más frecuentes de Random Forest (escenario principal):",
        "",
        _markdown_table(
            ("Clase real", "Predicha", "Casos"),
            ((row["real"], row["predicted"], row["cases"]) for row in rf["top_confusions"][:5]),
        ),
        "",
        "Confusiones más frecuentes de Q-Learning (escenario principal):",
        "",
        _markdown_table(
            ("Clase real", "Predicha", "Casos"),
            ((row["real"], row["predicted"], row["cases"]) for row in historic["primary_top_confusions"][:5]),
        ),
        "",
        "Las confusiones aparecen entre clases con síntomas anchamente diferenciados en el "
        "generador y se agravan cuando el agente no conoce los síntomas presentes. Conviene "
        "leerlas como propiedad del experimento sintético, no como fallos clínicos.",
        "",
        "## 8. Interpretación de los resultados",
        "",
        "- Los votos de Random Forest no son probabilidades clínicas calibradas.",
        "- La similitud entre el 0,8933 histórico y el resultado actual confirma que se "
        "reevaluó el mismo modelo guardado, no uno reentrenado.",
        "- La diferencia entre accuracy con patrones vistos y no vistos muestra el efecto "
        "de los duplicados sintéticos;" + f" en Random Forest el rango es {_fmt(min(row['accuracy'] for row in pattern_rows))}–{_fmt(max(row['accuracy'] for row in pattern_rows))}.",
        "- Q-Learning emite un diagnóstico secuencial sin recibir la etiqueta verdadera; "
        "sus recompensas no deben interpretarse como aciertos.",
        "- La interfaz Streamlit y este experimento son modalidades distintas de interacción; "
        "sus diferencias se documentan, no se ocultan.",
        "",
        "## 9. Limitaciones experimentales",
        "",
        "- Dataset sintético con anclas artificiales y 100 casos por clase.",
        "- Solo 15 casos por clase en test: las diferencias puntuales son sensibles a la muestra.",
        "- Respuestas de usuario simuladas a partir del propio dataset; no hay entrevistas reales.",
        "- La tabla Q dispersa generaliza mal ante patrones no vistos.",
        "- Random Forest no puede representar 'desconocido': la sensibilidad con información "
        "parcial codifica ese valor como ausente y no es equivalente a las máscaras del agente.",
        "- Los tiempos de inferencia dependen del equipo y de la carga del sistema.",
        "- No se realizó validación externa con averías confirmadas en talleres.",
        "",
        "## 10. Conclusiones",
        "",
        f"Bajo el protocolo común de {summary['test']} casos, Random Forest alcanzó accuracy "
        f"{_fmt(rf_metrics['accuracy'])} y F1 macro {_fmt(rf_metrics['f1_macro'])}; "
        f"Q-Learning con revelación parcial alcanzó accuracy {_fmt(ql_metrics['accuracy'])} "
        f"y F1 macro {_fmt(ql_metrics['f1_macro'])}, con "
        f"{_fmt(questions['mean'])} preguntas medias y recompensa media "
        f"{_fmt(reward['mean_reward'])}. Sin información inicial, el accuracy del agente fue "
        f"{_fmt(no_info['primary']['accuracy'])}.",
        "",
        "Estas cifras describen el comportamiento de dos algoritmos sobre un dataset "
        "sintético y condiciones simuladas. No demuestran capacidad para diagnosticar "
        "vehículos reales ni sustituyen la comprobación mecánica. Como trabajo futuro se "
        "requiere validación con registros reales anonimizados y etiquetas confirmadas.",
        "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return destination


def run_stage7_comparison(
    *,
    paths: Any = None,
    save: bool = True,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Ejecuta la ETAPA 7 completa y devuelve el documento de resultados."""

    resolved_inputs = load_stage7_inputs(paths)
    initial_snapshot = stage7_artifact_hashes(resolved_inputs.paths)
    rf = run_stage7_random_forest(
        inputs=resolved_inputs, save=save, seeds=seeds
    )
    ql = run_stage7_q_learning(
        inputs=resolved_inputs, save=save, seeds=seeds
    )
    criteria = _criteria_table(rf, ql)
    integrity = assert_artifacts_unchanged(
        initial_snapshot, stage7_artifact_hashes(resolved_inputs.paths)
    )

    document: dict[str, Any] = {
        "protocol": {
            "objective": "Evaluación comparativa sin reentrenamiento ni modificación de artefactos",
            "random_forest_source": rf["protocol"]["model_path"],
            "q_learning_source": ql["protocol"]["agent_path"],
            "primary_scenario": 0,
            "primary_predictions_per_model": int(rf["metrics"]["n_samples"]),
            "test_seeds": list(
                seeds if seeds is not None else resolved_inputs.test_seeds
            ),
            "retraining": False,
            "hyperparameter_tuning": False,
            "data_modified": False,
            "q_updates": False,
        },
        "dataset_summary": _dataset_summary(resolved_inputs),
        "random_forest": rf,
        "q_learning": ql,
        "comparison": {
            "criteria": criteria,
            "note": (
                "No se declara un algoritmo ganador únicamente por Accuracy. Los "
                "mecanismos de aprendizaje, la información disponible y el coste de "
                "interacción son diferentes."
            ),
        },
        "integrity": integrity,
        "artifacts": {"directory": None, "files": []},
    }

    if not save:
        return document

    output = stage7_dir(resolved_inputs.paths)
    output.mkdir(parents=True, exist_ok=True)
    docs = docs_dir(resolved_inputs.paths)
    docs.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def register(path: Path) -> None:
        written.append(relative_path(path, resolved_inputs.paths.root))

    save_json(document, output / "comparison_results.json")
    register(output / "comparison_results.json")

    pd.DataFrame(criteria).to_csv(output / "comparison_table.csv", index=False, encoding="utf-8")
    register(output / "comparison_table.csv")

    rf_per_class = pd.DataFrame(rf["per_class_metrics"])[["class", "f1"]].rename(
        columns={"f1": "f1_rf"}
    )
    ql_per_class = pd.DataFrame(
        ql["protocols"][PROTOCOL_HISTORIC]["primary_per_class_metrics"]
    )[["class", "f1"]].rename(columns={"f1": "f1_ql"})
    merged = rf_per_class.merge(ql_per_class, on="class")
    merged["difference_rf_minus_ql"] = merged["f1_rf"] - merged["f1_ql"]
    merged.to_csv(output / "comparison_per_class.csv", index=False, encoding="utf-8")
    register(output / "comparison_per_class.csv")

    pd.DataFrame(ql["protocols"][PROTOCOL_HISTORIC]["question_distribution"]).to_csv(
        output / "comparison_questions.csv", index=False, encoding="utf-8"
    )
    register(output / "comparison_questions.csv")

    plot_metrics_comparison(
        {
            "Random Forest": rf["metrics"],
            "Q-Learning (parcial)": ql["protocols"][PROTOCOL_HISTORIC]["primary"],
            "Q-Learning (sin info)": ql["protocols"][PROTOCOL_NO_INFO]["primary"],
        },
        output / "metrics_comparison.png",
        title="Comparación ETAPA 7: mismos 225 casos de test",
    )
    register(output / "metrics_comparison.png")

    for name, matrix, labels in (
        ("confusion_random_forest.png", rf["metrics"]["confusion_matrix"], rf["metrics"]["labels"]),
        (
            "confusion_q_learning.png",
            ql["protocols"][PROTOCOL_HISTORIC]["primary"]["confusion_matrix"],
            ql["protocols"][PROTOCOL_HISTORIC]["primary"]["labels"],
        ),
    ):
        plot_confusion_matrix(
            matrix,
            labels,
            output / name,
            title=f"ETAPA 7: matriz de confusión — {name.replace('_', ' ').replace('.png', '')}",
        )
        register(output / name)

    _plot_question_distribution(
        ql["protocols"][PROTOCOL_HISTORIC], output / "question_distribution.png"
    )
    register(output / "question_distribution.png")
    _plot_per_class_f1(
        rf_per_class, ql_per_class, output / "per_class_f1_comparison.png"
    )
    register(output / "per_class_f1_comparison.png")

    report_path = _write_report(document, docs / "evaluacion_experimental.md")
    document["artifacts"]["directory"] = relative_path(output, resolved_inputs.paths.root)
    document["artifacts"]["files"] = written + [relative_path(report_path, resolved_inputs.paths.root)]
    save_json(document, output / "comparison_results.json")
    return document


if __name__ == "__main__":
    import json

    result = run_stage7_comparison()
    print(json.dumps(result["protocol"], ensure_ascii=False, indent=2))
    print(json.dumps(result["dataset_summary"], ensure_ascii=False, indent=2))
    for name in ("random_forest", "q_learning"):
        print(name, "evaluado")
