"""Evaluación experimental del agente Q-Learning ya guardado.

ETAPA 7. El agente se ejecuta con el entorno de **inferencia** de la ETAPA 6
(``InteractiveDiagnosticEnvironment``), que no conoce la avería verdadera. Un
"usuario" simulado responde `Sí`/`No` leyendo únicamente el vector de 30
síntomas del registro de test. La etiqueta verdadera se consulta **después**,
solo para calcular métricas y la recompensa retrospectiva.

Se respetan: política greedy (``training=False``, ε = 0), máximo de 10
preguntas, coste −0,2 por pregunta, máscaras ``known_mask``/``positive_mask`` y
las semillas guardadas. No se actualiza la tabla Q ni se reentrena.
"""

from __future__ import annotations

import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..data.catalogs import ID_COLUMN
from ..reinforcement.evaluation import (
    EpisodeResult,
    performance_by_questions,
    split_results_by_pattern,
    summarize_results,
)
from ..reinforcement.interactive import InteractiveDiagnosticEnvironment
from .comparison import _top_confusions
from .metrics import compute_classification_metrics
from .stage7_common import (
    Stage7Error,
    Stage7Inputs,
    assert_artifacts_unchanged,
    integrity_section,
    load_stage7_inputs,
    relative_path,
    stage7_artifact_hashes,
    stage7_dir,
    weighted_f1,
)

PRIMARY_SCENARIO_INDEX = 0
PROTOCOL_HISTORIC = "historico_revelacion_parcial"
PROTOCOL_NO_INFO = "sin_informacion_inicial"


def q_table_signature(agent: Any) -> str:
    """Firma determinista de la tabla Q; detecta cualquier actualización."""

    entries = sorted(
        (int(known), int(positive), sorted((int(a), float(v)) for a, v in values.items()))
        for (known, positive), values in agent.q_table.items()
    )
    return str(entries)


def reveal_initial_symptoms(
    environment: InteractiveDiagnosticEnvironment,
    symptoms: np.ndarray,
    rng: np.random.Generator,
    fraction: float,
) -> tuple[int, int]:
    """Revela síntomas presentes conocidos de antemano, sin contar preguntas.

    Reproduce la regla de ``DiagnosticEnvironment.reset`` de la ETAPA 4:
    ``ceil(fracción · n_presentes)``, al menos uno si hay síntomas presentes.
    Con ``fraction = 0`` no se revela nada (protocolo de la interfaz).
    """

    if not 0.0 <= fraction <= 1.0:
        raise Stage7Error("La fracción inicial debe estar en [0, 1]")
    positive_indices = np.flatnonzero(symptoms)
    total_positive = int(positive_indices.size)
    if total_positive == 0 or fraction <= 0.0:
        chosen: np.ndarray = np.asarray([], dtype=int)
    else:
        count = min(max(1, int(np.ceil(total_positive * fraction))), total_positive)
        chosen = np.sort(rng.choice(positive_indices, size=count, replace=False))
    for index in chosen:
        environment.answer_question(int(index), True)
    observation = environment.current_observation
    return int(observation.known_count), total_positive


def run_simulated_episode(
    environment: InteractiveDiagnosticEnvironment,
    symptoms: np.ndarray,
    agent: Any,
    rng: np.random.Generator,
    *,
    max_steps: int,
) -> bool:
    """Ejecuta una entrevista greedy. Devuelve True si emite un diagnóstico.

    El agente recibe solo ``Observation`` y acciones permitidas. La única
    información de la etiqueta real está fuera de esta función: el simulador de
    usuario consulta el vector de síntomas, nunca ``diagnosis``.
    """

    observation = environment.current_observation
    for _ in range(int(max_steps)):
        allowed = environment.allowed_actions(observation)
        action, _ = agent.select_action(
            observation, allowed, training=False, rng=rng
        )
        if environment.is_question(action):
            # Usuario simulado: responde sobre un síntoma observable.
            step = environment.step(action, positive=bool(int(symptoms[action])))
        else:
            step = environment.step(action)
        if step.done:
            return True
        observation = step.observation
    return False


def _summarize_episodes(
    results: Sequence[EpisodeResult],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Métricas estándar más F1 weighted, calculadas después de la inferencia."""

    if not results:
        raise Stage7Error("No hay episodios para resumir")
    true_names = [class_names[result.true_class_index] for result in results]
    predicted_names = [class_names[result.predicted_class_index] for result in results]
    summary = dict(summarize_results(results, class_names))
    summary["f1_weighted"] = weighted_f1(
        true_names, predicted_names, labels=tuple(class_names)
    )
    return summary


def _per_class_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in summary["labels"]:
        entry = summary["classification_report"].get(label, {})
        rows.append(
            {
                "class": label,
                "support": int(entry.get("support", 0)),
                "precision": float(entry.get("precision", 0.0)),
                "recall": float(entry.get("recall", 0.0)),
                "f1": float(entry.get("f1-score", 0.0)),
            }
        )
    return rows


def _initial_info_analysis(
    results: Sequence[EpisodeResult],
    details: pd.DataFrame,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Rendimiento según síntomas conocidos al inicio y según preguntas."""

    results_by_index = list(results)
    buckets: list[dict[str, Any]] = []
    for known_count in sorted(details["initial_known_count"].unique().tolist()):
        mask = details["initial_known_count"].astype(int).to_numpy() == int(known_count)
        subset = [result for result, keep in zip(results_by_index, mask) if keep]
        metrics = _summarize_episodes(subset, class_names)
        buckets.append(
            {
                "initial_known_count": int(known_count),
                "episodes": int(mask.sum()),
                "share": float(mask.mean()),
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "mean_questions": metrics["mean_questions"],
                "mean_reward": metrics["mean_reward"],
            }
        )

    partial = details["all_positives_known"].astype(bool).to_numpy()
    partial_groups: list[dict[str, Any]] = []
    for name, mask in (
        ("informacion_parcial", ~partial),
        ("todos_los_sintomas_presentes_conocidos", partial),
    ):
        if not bool(mask.any()):
            continue
        subset = [result for result, keep in zip(results_by_index, mask) if keep]
        metrics = _summarize_episodes(subset, class_names)
        partial_groups.append(
            {
                "group": name,
                "episodes": int(mask.sum()),
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "mean_questions": metrics["mean_questions"],
                "mean_reward": metrics["mean_reward"],
            }
        )

    return {
        "by_initial_known_symptoms": buckets,
        "by_initial_completeness": partial_groups,
        "note": (
            "Los grupos describen episodios simulados sobre 225 casos repetidos con "
            "distintas semillas; no son muestras independientes."
        ),
    }


def _pattern_analysis(
    results: Sequence[EpisodeResult],
    unseen_mask: np.ndarray,
    n_scenarios: int,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compara patrones de test vistos y no vistos en train."""

    seen, unseen = split_results_by_pattern(results, unseen_mask, n_scenarios)
    rows: list[dict[str, Any]] = []
    for name, subset in (("patron_visto_en_train", seen), ("patron_no_visto_en_train", unseen)):
        if not subset:
            continue
        metrics = _summarize_episodes(subset, class_names)
        rows.append(
            {
                "group": name,
                "episodes": metrics["episodes"],
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
                "mean_questions": metrics["mean_questions"],
                "mean_reward": metrics["mean_reward"],
            }
        )
    return {
        "definition": "Patrones de 30 síntomas de test ausentes en train, sin eliminar filas.",
        "groups": rows,
    }


def run_q_learning_protocol(
    inputs: Stage7Inputs,
    *,
    fraction: float,
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Evalúa una condición inicial concreta con el agente guardado."""

    seed_tuple = tuple(int(seed) for seed in seeds)
    if not seed_tuple or len(set(seed_tuple)) != len(seed_tuple):
        raise Stage7Error("Las semillas deben ser únicas y no estar vacías")

    prepared = inputs.prepared
    class_names = prepared.class_names
    class_to_index = {name: index for index, name in enumerate(class_names)}
    true_indices = np.asarray(
        [class_to_index[str(label)] for label in prepared.y_test], dtype=int
    )
    case_ids = (
        inputs.dataset.loc[prepared.X_test.index, ID_COLUMN].astype(str).tolist()
    )
    X_values = prepared.X_test.to_numpy(dtype=int)

    config = inputs.env_config
    max_steps = config.rewards.max_questions + 1
    signature_before = q_table_signature(inputs.agent)
    epsilon_before = float(inputs.agent.epsilon)

    results: list[EpisodeResult] = []
    details: list[dict[str, Any]] = []
    durations: list[float] = []

    for scenario, seed in enumerate(seed_tuple):
        scenario_rng = np.random.default_rng(seed)
        for case_index, symptoms in enumerate(X_values):
            environment = InteractiveDiagnosticEnvironment(
                feature_names=prepared.feature_names,
                class_names=class_names,
                symptom_questions=inputs.question_texts,
                config=config,
            )
            environment.reset()
            initial_known, total_positive = reveal_initial_symptoms(
                environment, symptoms, scenario_rng, fraction
            )

            start = perf_counter()
            completed = run_simulated_episode(
                environment, symptoms, inputs.agent, scenario_rng, max_steps=max_steps
            )
            durations.append(perf_counter() - start)
            if not completed:
                raise Stage7Error(
                    f"El episodio caso={case_index} semilla={seed} no emitió diagnóstico"
                )

            predicted_index = int(environment.predicted_class_index)
            questions = int(environment.questions_asked)
            true_index = int(true_indices[case_index])
            correct = predicted_index == true_index
            # Recompensa retrospectiva: la etiqueta real no se usó durante la decisión.
            reward = float(
                config.rewards.question_cost * questions
                + (
                    config.rewards.correct_diagnosis
                    if correct
                    else config.rewards.incorrect_diagnosis
                )
            )
            results.append(
                EpisodeResult(
                    case_index=case_index,
                    case_id=case_ids[case_index],
                    scenario=scenario,
                    scenario_seed=seed,
                    true_class_index=true_index,
                    predicted_class_index=predicted_index,
                    correct=correct,
                    questions=questions,
                    reward=reward,
                    reached_question_limit=questions >= config.rewards.max_questions,
                )
            )
            details.append(
                {
                    "case_index": case_index,
                    "case_id": case_ids[case_index],
                    "scenario": scenario,
                    "scenario_seed": seed,
                    "diagnosis_true": class_names[true_index],
                    "diagnosis_pred": class_names[predicted_index],
                    "correct": bool(correct),
                    "questions": questions,
                    "reward": reward,
                    "initial_known_count": initial_known,
                    "total_positive_symptoms": total_positive,
                    "all_positives_known": bool(
                        total_positive > 0 and initial_known == total_positive
                    ),
                    "reached_question_limit": bool(
                        questions >= config.rewards.max_questions
                    ),
                }
            )

    signature_after = q_table_signature(inputs.agent)
    epsilon_after = float(inputs.agent.epsilon)
    q_table_unchanged = signature_before == signature_after
    epsilon_unchanged = epsilon_before == epsilon_after
    if not q_table_unchanged or not epsilon_unchanged:
        raise Stage7Error("La evaluación modificó la tabla Q o epsilon del agente")

    primary_results = [result for result in results if result.scenario == PRIMARY_SCENARIO_INDEX]
    primary = _summarize_episodes(primary_results, class_names)
    overall = _summarize_episodes(results, class_names)
    details_frame = pd.DataFrame(details)
    primary_duration = float(np.mean(durations[: len(primary_results)]))
    questions = np.asarray([result.questions for result in results], dtype=int)

    primary_metrics_object = compute_classification_metrics(
        [class_names[r.true_class_index] for r in primary_results],
        [class_names[r.predicted_class_index] for r in primary_results],
        labels=class_names,
    )
    primary_confusions = _top_confusions(primary_metrics_object, limit=10)

    return {
        "protocol": {
            "environment": "InteractiveDiagnosticEnvironment (sin etiqueta verdadera)",
            "policy": "greedy (training=False, epsilon=0)",
            "q_table_unchanged": q_table_unchanged,
            "epsilon_unchanged": epsilon_unchanged,
            "initial_reveal_fraction": float(fraction),
            "seeds": list(seed_tuple),
            "primary_scenario": PRIMARY_SCENARIO_INDEX,
            "primary_seed": int(seed_tuple[PRIMARY_SCENARIO_INDEX]),
            "question_cost": float(config.rewards.question_cost),
            "max_questions": int(config.rewards.max_questions),
            "correct_reward": float(config.rewards.correct_diagnosis),
            "incorrect_reward": float(config.rewards.incorrect_diagnosis),
            "masks": ["known_mask", "positive_mask"],
            "true_label_access": (
                "Solo en la capa de evaluación, después de emitir el diagnóstico, "
                "para métricas y recompensa retrospectiva."
            ),
            "simulated_user": "Respuestas exactas sobre síntomas del dataset sintético",
            "data_origin": "synthetic",
            "warning": (
                "Las recompensas y respuestas son simuladas; no son pruebas físicas "
                "ni evidencia de precisión diagnóstica en talleres."
            ),
        },
        "primary": primary,
        "primary_per_class_metrics": _per_class_rows(primary),
        "primary_top_confusions": primary_confusions,
        "overall": overall,
        "question_distribution": performance_by_questions(results).to_dict(orient="records"),
        "initial_info_analysis": _initial_info_analysis(results, details_frame, class_names),
        "pattern_analysis": _pattern_analysis(
            results, inputs.unseen_mask, len(seed_tuple), class_names
        ),
        "questions_summary": {
            "mean": float(questions.mean()),
            "median": float(np.median(questions)),
            "max": int(questions.max()),
            "min": int(questions.min()),
            "episodes_at_limit": int((questions >= config.rewards.max_questions).sum()),
            "diagnoses_completed": int(len(results)),
            "diagnoses_completed_rate": 1.0,
            "episodes": int(len(results)),
            "cases": int(len(prepared.X_test)),
        },
        "inference_time": {
            "total_seconds": float(sum(durations)),
            "mean_ms_per_episode": float(1000.0 * float(np.mean(durations))),
            "primary_mean_ms_per_episode": float(1000.0 * primary_duration),
            "note": (
                "Tiempos de una ejecución local con Python "
                + sys.version.split()[0]
                + "; incluye interacción simulada y selección de acción, no entrenamiento."
            ),
        },
        "episodes": details,
        "integrity": integrity_section(inputs),
    }


def run_stage7_q_learning(
    *,
    paths: Any = None,
    save: bool = True,
    inputs: Stage7Inputs | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Ejecuta ambos protocolos de evaluación y devuelve un documento."""

    resolved_inputs = inputs or load_stage7_inputs(paths)
    scenario_seeds = tuple(seeds) if seeds is not None else resolved_inputs.test_seeds
    initial_snapshot = stage7_artifact_hashes(resolved_inputs.paths)

    historic = run_q_learning_protocol(
        resolved_inputs,
        fraction=resolved_inputs.env_config.initial_reveal_fraction,
        seeds=scenario_seeds,
    )
    no_info = run_q_learning_protocol(
        resolved_inputs,
        fraction=0.0,
        seeds=scenario_seeds,
    )

    document: dict[str, Any] = {
        "protocol": {
            "objective": (
                "Evaluar la política guardada con usuarios simulados, sin entregar la "
                "etiqueta verdadera al agente durante la inferencia."
            ),
            "agent_path": relative_path(
                resolved_inputs.paths.models_dir / "q_learning" / "agent.json",
                resolved_inputs.paths.root,
            ),
            "split": "test",
            "n_cases": int(len(resolved_inputs.prepared.X_test)),
            "n_scenarios": len(scenario_seeds),
            "primary_comparability": (
                "El protocolo histórico usa la misma fracción inicial y semillas que "
                "la ETAPA 4; el protocolo sin información inicial mide el escenario "
                "de la interfaz Streamlit."
            ),
            "retraining": False,
            "q_updates": False,
        },
        "protocols": {
            PROTOCOL_HISTORIC: historic,
            PROTOCOL_NO_INFO: no_info,
        },
        "integrity": assert_artifacts_unchanged(
            initial_snapshot, stage7_artifact_hashes(resolved_inputs.paths)
        ),
    }

    if save:
        output = stage7_dir(resolved_inputs.paths)
        output.mkdir(parents=True, exist_ok=True)
        from .metrics import save_json  # importación local para evitar ciclos innecesarios

        save_json(document, output / "ql_results.json")
        for name, protocol in document["protocols"].items():
            pd.DataFrame(protocol["episodes"]).to_csv(
                output / f"ql_episodes_{name}.csv", index=False, encoding="utf-8"
            )
            pd.DataFrame(protocol["primary_per_class_metrics"]).to_csv(
                output / f"ql_per_class_{name}.csv", index=False, encoding="utf-8"
            )
            pd.DataFrame(protocol["question_distribution"]).to_csv(
                output / f"ql_questions_{name}.csv", index=False, encoding="utf-8"
            )

    return document


if __name__ == "__main__":
    import json

    result = run_stage7_q_learning()
    print(json.dumps(result["protocols"][PROTOCOL_HISTORIC]["primary"], ensure_ascii=False, indent=2, default=str))
