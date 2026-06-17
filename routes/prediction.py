"""
Routes pour les prédictions de demande - OPTIMINE 243
Architecture: Blueprint Flask avec séparation claire des responsabilités
  - Validation isolée dans PredictionParamsSchema
  - Logique métier déléguée à PredictionService
  - Réponses standardisées via ResponseFactory
  - Zéro duplication entre GET et POST
"""

from __future__ import annotations

import pandas as pd
import math
from flask import Blueprint, request, jsonify, current_app
from sqlalchemy import text

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import wraps
from typing import Any
import logging
import uuid

from flask import Blueprint, request, jsonify, Response

from services.optimization import predict_demand, predict_demand_batch

logger = logging.getLogger(__name__)

prediction_bp = Blueprint("prediction", __name__, url_prefix="/api/prediction")


# ==================== SCHEMA & VALIDATION ====================

@dataclass
class InventoryParams:
    """Paramètres d'inventaire — seul objet qui traverse toute la chaîne."""
    article_code: str

    def to_service_kwargs(self) -> dict[str, Any]:
        return {"article_code": self.article_code}


class ValidationError(ValueError):
    def __init__(self, message: str, code: str = "VALIDATION_ERROR"):
        super().__init__(message)
        self.code = code


class PredictionParamsSchema:
    """
    Responsabilité unique : parser + valider les entrées HTTP.
    Aucune logique métier ici.
    """

    @classmethod
    def from_request(cls) -> dict[str, Any]:
        """Parse selon la méthode HTTP et retourne un dict brut."""
        if request.method == "GET":
            # Le code est extrait de l'URL par Flask, pas besoin de query string
            return {}
        return cls._from_json_body()

    @classmethod
    def _from_json_body(cls) -> dict[str, Any]:
        if not request.is_json:
            raise ValidationError("Content-Type doit être application/json", "INVALID_CONTENT_TYPE")
        data = request.get_json(silent=True)
        if not data:
            raise ValidationError("Corps JSON requis", "EMPTY_BODY")

        request._cached_json = data
        return {
            "article_code": data.get("article_code")
        }

    @classmethod
    def validate(cls, raw: dict[str, Any]) -> dict[str, Any]:
        """Valide la présence et le format du code de l'article JDE."""
        # Si on est en méthode POST, on valide le corps JSON
        if request.method == "POST":
            code = raw.get("article_code")
            if not code or not isinstance(code, str) or not code.strip():
                raise ValidationError("Le champ 'article_code' est requis et doit être une chaîne de caractères non vide", "INVALID_ARTICLE_CODE")
            raw["article_code"] = code.strip()
        return raw


# ==================== SERVICE LAYER ====================

class PredictionService:
    """
    Responsabilité unique : orchestrer l'appel à predict_demand
    et normaliser son résultat.
    """

    @staticmethod
    def run(params: InventoryParams) -> dict[str, Any]:
        result = predict_demand(**params.to_service_kwargs())

        if result is None:
            raise LookupError(f"Aucune donnée pour l'article {params.article_code}")

        if "error" in result and result.get("error"):
             raise ValueError(result["error"])

        return result

    @staticmethod
    def run_batch(article_codes: list[str]) -> tuple[list, list]:
        successes, errors = [], []

        clean_codes = []
        for idx, code in enumerate(article_codes):
            code_str = str(code) if code is not None else ""
            if code_str.strip():
                clean_codes.append(code_str.strip())
            else:
                errors.append({"index": idx, "article_code": code, "error": "article_code invalide ou manquant"})

        if not clean_codes:
            return successes, errors

        batch_results = predict_demand_batch(clean_codes)

        if "error" in batch_results:
            for code in clean_codes:
                errors.append({"index": -1, "article_code": code, "error": batch_results["error"]})
            return successes, errors

        for idx, code in enumerate(clean_codes):
            res = batch_results.get(code)
            if res:
                if "error" in res:
                    errors.append({"index": idx, "article_code": code, "error": res["error"]})
                else:
                    successes.append({
                        "article_code": code,
                        "designation": res.get("designation"),
                        "ai_predicted_demand": res.get("ai_predicted_demand"),
                        "current_stock": res.get("current_stock"),
                        "reorder_point": res.get("reorder_point"),
                        "suggested_order_qty": res.get("suggested_order_qty"),
                        "recommendation": res.get("recommendation"),
                        "urgency": res.get("urgency")
                    })
            else:
                errors.append({"index": idx, "article_code": code, "error": "Pas de résultat retourné"})

        return successes, errors


# ==================== RESPONSE FACTORY ====================

class ResponseFactory:
    """Construit les réponses JSON standardisées."""

    @staticmethod
    def success(data: dict, status: int = 200) -> tuple[Response, int]:
        request_id = getattr(request, "request_id", str(uuid.uuid4()))
        return jsonify({
            "status": "success",
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": data
        }), status

    @staticmethod
    def error(message: str, code: str, status: int) -> tuple[Response, int]:
        request_id = getattr(request, "request_id", str(uuid.uuid4()))
        return jsonify({
            "status": "error",
            "message": message,
            "error_code": code,
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }), status


# ==================== DÉCORATEURS ====================

def with_request_id(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        request.request_id = str(uuid.uuid4())
        return f(*args, **kwargs)
    return decorated


def validate_inventory_params(f):
    """Parse + valide les paramètres d'inventaire, stocke dans request.inventory_params."""
    @wraps(f)
    def decorated(*args, **kwargs):
        try:
            raw = PredictionParamsSchema.from_request()
            request.inventory_params = PredictionParamsSchema.validate(raw)
        except ValidationError as exc:
            return ResponseFactory.error(str(exc), exc.code, 400)
        return f(*args, **kwargs)
    return decorated


# ==================== HELPER PRIVÉ ====================

def _build_prediction_response(result: dict) -> dict:
    """Construit le payload final de réponse pour une prédiction unitaire."""
    return {
        "article_code": result["article_code"],
        "designation": result["designation"],
        "ai_predicted_demand": result["ai_predicted_demand"],
        "logistics_metrics": {
            "current_stock": result["current_stock"],
            "reorder_point": result["reorder_point"],
            "suggested_order_qty": result["suggested_order_qty"],
        },
        "decision_support": {
            "recommendation": result["recommendation"],
            "urgency": result["urgency"],
        },
        "model_info": {
            "name": "Optimine Global Ensemble Model",
            "components": ["XGBoost", "RandomForest", "GradientBoosting"],
            "version": "243.1.0"
        }
    }


def _predict_for_article(article_code: str) -> tuple[Response, int]:
    """Logique commune GET /predict/<code_article> et POST /predict."""
    if not article_code or not article_code.strip():
        return ResponseFactory.error("Le code de l'article ne peut pas être vide", "INVALID_ARTICLE_CODE", 400)

    article_code = article_code.strip()
    inventory = InventoryParams(article_code=article_code)

    logger.info(" Calcul des prédictions de stock pour l'article=%s", article_code)

    try:
        result = PredictionService.run(inventory)
    except LookupError as exc:
        return ResponseFactory.error(str(exc), "ARTICLE_NOT_FOUND", 404)
    except ValueError as exc:
        return ResponseFactory.error(str(exc), "PREDICTION_ERROR", 400)
    except Exception as exc:
        logger.exception(" Erreur critique inattendue pour l'article=%s", article_code)
        return ResponseFactory.error("Erreur interne lors du traitement algorithmique", "INTERNAL_SERVER_ERROR", 500)

    logger.info("Analyse complétée article=%s prédiction=%d urgency=%s", article_code, result["ai_predicted_demand"], result["urgency"])
    return ResponseFactory.success(_build_prediction_response(result))


# ==================== ENDPOINTS ====================

@prediction_bp.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ready",
        "service": "Optimine 243 Demand Prediction API",
        "engine": "VotingRegressor Ensemble (XGBoost + RF + GB)",
        "target_infrastructure": "Kamoa/Kakula Supply Chain",
        "version": "2.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }), 200


@prediction_bp.route("/predict/<string:article_code>", methods=["GET"])
@with_request_id
@validate_inventory_params
def predict_get(article_code: str):
    return _predict_for_article(article_code)

@prediction_bp.route("/upload-csv", methods=["POST"])
@with_request_id
def upload_csv():
    if 'file' not in request.files:
        return ResponseFactory.error('Aucun fichier fourni', 'NO_FILE_PART', 400)
    file = request.files['file']
    if file.filename == '':
        return ResponseFactory.error('Aucun fichier sélectionné', 'NO_SELECTED_FILE', 400)
    if not file.filename.endswith('.csv'):
        return ResponseFactory.error('Le fichier doit être un CSV', 'INVALID_FILE_TYPE', 400)

    try:
        df = pd.read_csv(file)

        # Vérification des colonnes nécessaires minimales
        required_columns = ['ItemNo', 'ItemDesc', 'Avg Cons Units / Month', 'SoH Item Balance', 'AvgCost']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            return ResponseFactory.error(f'Colonnes manquantes dans le CSV: {", ".join(missing_columns)}', 'MISSING_COLUMNS', 400)

        # Nettoyage et préparation des données
        numeric_cols = [
            'Avg Cons Units / Month', 'Min Qty', 'Max Qty', 'SoH Item Balance',
            'Open PO Qty', 'In Transit Qty', 'In Receipt Qty', 'Avg OR to First Rec',
            'Last 3 Cons Units', 'Last 6 Cons Units', 'Last 12 Cons Units',
            'Last 18 Cons Units', 'Last 24 Cons Units', 'AvgCost'
        ]
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            else:
                df[col] = 0

        df['ItemNo'] = df['ItemNo'].astype(str)
        df['ItemDesc'] = df['ItemDesc'].fillna('').astype(str)

        results = []

        # 1. Classe ABC (Pré-calcul pour tous les articles actifs)
        df['CalculatedValue'] = df['Avg Cons Units / Month'] * df['AvgCost']
        
        # Filtre les articles actifs pour le calcul ABC
        active_items_df = df[df['Avg Cons Units / Month'] > 0].copy()
        
        if not active_items_df.empty:
            active_items_df = active_items_df.sort_values(by='CalculatedValue', ascending=False).reset_index(drop=True)
            active_items_df['CumulativeValue'] = active_items_df['CalculatedValue'].cumsum()
            total_active_value = active_items_df['CalculatedValue'].sum()
            
            if total_active_value > 0:
                active_items_df['CumulativePercentage'] = (active_items_df['CumulativeValue'] / total_active_value) * 100
            else:
                active_items_df['CumulativePercentage'] = 0

            def assign_abc_class(row):
                if row['CumulativePercentage'] <= 80:
                    return "A"
                elif row['CumulativePercentage'] <= 95:
                    return "B"
                else:
                    return "C"
            active_items_df['ABC_Class'] = active_items_df.apply(assign_abc_class, axis=1)
        else:
            active_items_df['ABC_Class'] = "N"

        # Fusion des classes ABC avec le DataFrame original
        df = df.merge(active_items_df[['ItemNo', 'ABC_Class']], on='ItemNo', how='left')
        df['ABC_Class'] = df['ABC_Class'].fillna('N')

        # Calcul pour chaque article
        for index, row in df.iterrows():
            item_no = row['ItemNo']
            item_desc = row['ItemDesc']
            avg_cons_month = row['Avg Cons Units / Month']
            soh_balance = row['SoH Item Balance']
            avg_cost = row['AvgCost']
            lead_time_months = row['Avg OR to First Rec']
            
            last_3_cons = row['Last 3 Cons Units']
            last_6_cons = row['Last 6 Cons Units']
            last_12_cons = row['Last 12 Cons Units']

            abc_class = row['ABC_Class']

            if avg_cons_month <= 0:
                # Article inactif
                demande_ia = 0
                eoq = 0
                rop = 0
            else:
                # 4. Demande IA
                if last_3_cons > 0 or last_6_cons > 0 or last_12_cons > 0:
                    demande_ia_calc = (0.5 * last_3_cons) + (0.3 * last_6_cons) + (0.2 * last_12_cons)
                else:
                    demande_ia_calc = avg_cons_month
                demande_ia = math.ceil(max(0, demande_ia_calc))

                # 2. EOQ
                cost_commande = 50
                taux_stockage = 0.25
                avg_cons_annuelle = avg_cons_month * 12
                
                cout_stockage = avg_cost * taux_stockage if avg_cost > 0 else 0.01

                if avg_cons_annuelle > 0 and cout_stockage > 0:
                    eoq = max(1, int(round(math.sqrt((2 * avg_cons_annuelle * cost_commande) / cout_stockage))))
                else:
                    eoq = 0

                # 3. ROP
                effective_lead_time = 2 if lead_time_months <= 0 else lead_time_months
                stock_securite = avg_cons_month * 0.5 * effective_lead_time
                rop = int(round((avg_cons_month * effective_lead_time) + stock_securite))
                rop = max(0, rop)

            results.append({
                "Code Article": item_no,
                "Désignation": item_desc,
                "Classe": abc_class,
                "Stock Actuel": int(soh_balance),
                "Demande IA": demande_ia,
                "EOQ": eoq,
                "ROP": rop
            })

        return ResponseFactory.success({"predictions": results})

    except Exception as e:
        logger.exception("Erreur lors de l'analyse et des calculs du CSV.")
        return ResponseFactory.error(f"Erreur interne: {str(e)}", "CSV_PROCESSING_ERROR", 500)


@prediction_bp.route("/predict", methods=["POST"])
@with_request_id
@validate_inventory_params
def predict_post():
    data = getattr(request, "_cached_json", None) or request.get_json()
    article_code = data.get("article_code") if data else None
    return _predict_for_article(article_code)


@prediction_bp.route("/batch-predict", methods=["POST"])
@with_request_id
def batch_predict():
    data = request.get_json(silent=True)
    if not data or not isinstance(data.get("articles"), list):
        return ResponseFactory.error("Format requis: {'articles': ['CODE1', 'CODE2']}", "INVALID_BATCH_FORMAT", 400)

    articles = data["articles"]
    if len(articles) > 500:
        return ResponseFactory.error("Maximum 500 articles par lot", "BATCH_TOO_LARGE", 400)

    successes, errors = PredictionService.run_batch(articles)

    logger.info(" Batch — succès=%d échecs=%d", len(successes), len(errors))
    
    # Adaptation pour renvoyer le format demandé
    formatted_successes = []
    for s in successes:
        formatted_successes.append({
            "Code Article": s.get("article_code", ""),
            "Désignation": s.get("designation", ""),
            "Classe": "N", # Not calculated by AI model currently, defaulting to N
            "Stock Actuel": s.get("current_stock", 0),
            "Demande IA": s.get("ai_predicted_demand", 0),
            "EOQ": s.get("suggested_order_qty", 0),
            "ROP": s.get("reorder_point", 0)
        })

    return jsonify({
        "status": "success",
        "request_id": getattr(request, "request_id", str(uuid.uuid4())),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": {
            "predictions": formatted_successes,
            "errors": errors
        }
    }), 200


# ==================== MIDDLEWARES ====================

@prediction_bp.after_request
def add_security_headers(response: Response) -> Response:
    response.headers.update({
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "X-XSS-Protection": "1; mode=block",
        "X-Request-ID": getattr(request, "request_id", ""),
    })
    return response


@prediction_bp.errorhandler(404)
def not_found(_):
    return ResponseFactory.error("Endpoint de prédiction non trouvé", "NOT_FOUND", 404)


@prediction_bp.errorhandler(405)
def method_not_allowed(_):
    return ResponseFactory.error(f"Méthode {request.method} non autorisée pour ce point d'accès", "METHOD_NOT_ALLOWED", 405)


@prediction_bp.errorhandler(500)
def internal_error(error):
    logger.error("Erreur 500: %s", error)
    return ResponseFactory.error("Erreur interne du serveur de prédiction Optimine", "INTERNAL_SERVER_ERROR", 500)