import numpy as np
import pandas as pd

from sklearn.model_selection import cross_validate
from sklearn.utils.multiclass import type_of_target
from sklearn.base import clone


class EvaluaModelos:

    def __init__(self, cv=5):

        self.cv = cv
        self.resultados = []
        self.modelos_entrenados = {}
        self.predicciones = {}
        self.modelos = None

    # =========================
    # DEFINIR MODELOS
    # =========================
    def definir_modelos(self, modelos):

        if not isinstance(modelos, dict) or len(modelos) == 0:
            print("⚠️ Debes definir modelos como {'nombre': modelo}")
            return

        self.modelos = modelos

    # =========================
    # MÉTRICAS
    # =========================
    def metricas_evaluacion(self, target_type):

        if target_type == 'binary':

            return 'Clasificación Binaria', {
                'accuracy': 'accuracy',
                'precision': 'precision',
                'recall': 'recall',
                'f1': 'f1',
                'roc_auc': 'roc_auc'
            }

        elif target_type == 'multiclass':

            return 'Clasificación Multiclase', {
                'accuracy': 'accuracy',
                'precision_macro': 'precision_macro',
                'recall_macro': 'recall_macro',
                'f1_macro': 'f1_macro',
                'roc_auc_ovr': 'roc_auc_ovr'
            }

        elif target_type == 'continuous':

            return 'Regresión', {
                'r2': 'r2',
                'neg_mean_absolute_error': 'neg_mean_absolute_error',
                'neg_root_mean_squared_error': 'neg_root_mean_squared_error'
            }

        else:
            raise ValueError(f"Tipo no soportado: {target_type}")

    # =========================
    # EVALUACIÓN INDIVIDUAL
    # =========================
    def evaluar_modelo_cv(self, modelo, X, y, nombre_modelo=None):

        if nombre_modelo is None:
            nombre_modelo = modelo.__class__.__name__

        target_type = type_of_target(y)

        problem_type, scoring = self.metricas_evaluacion(target_type)

        scores = cross_validate(
            modelo,
            X,
            y,
            cv=self.cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
            error_score='raise'
        )

        # =========================
        # ENTRENAMIENTO FINAL
        # =========================
        modelo_entrenado = clone(modelo)
        modelo_entrenado.fit(X, y)

        self.modelos_entrenados[nombre_modelo] = modelo_entrenado

        # =========================
        # PREDICCIONES (para análisis posterior)
        # =========================
        y_pred = modelo_entrenado.predict(X)

        self.predicciones[nombre_modelo] = {
            "y_real": y,
            "y_pred": y_pred
        }

        # =========================
        # RESULTADOS
        # =========================
        results = {
            "Model": nombre_modelo,
            "Problem Type": problem_type
        }

        for metric in scoring.keys():

            values = scores[f"test_{metric}"]

            if metric.startswith("neg_"):
                values = -values
                metric_name = metric.replace("neg_", "")
            else:
                metric_name = metric

            results[f"{metric_name} Mean"] = np.mean(values)
            results[f"{metric_name} Std"] = np.std(values)

        self.resultados.append(results)

        return pd.DataFrame([results])
    
    def evaluar_modelos(self, X, y):

        if self.modelos is None:
            print("⚠️ No hay modelos definidos")
            return

        for nombre, modelo in self.modelos.items():
            print(f"Evaluando: {nombre}")

            self.evaluar_modelo_cv(modelo, X, y, nombre)