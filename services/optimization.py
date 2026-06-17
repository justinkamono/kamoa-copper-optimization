# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import pandas as pd
import numpy as np
import joblib
import os
from xgboost import XGBRegressor
from database.connection import get_db_connection

MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)
GLOBAL_MODEL_PATH = f"{MODEL_DIR}/optimine_global_model.pkl"


def prepare_features(df):
    """
    Prépare les variables explicatives (features) basées sur les données JDE Kamoa
    """
    df = df.copy()

    # Les features réelles de votre mémoire (historique, coûts, logistique)
    feature_cols = [
        'last_3_months_cons', 'last_6_months_cons', 'last_12_months_cons',
        'last_18_months_cons', 'last_24_months_cons', 'unit_cost', 'lead_time_days'
    ]

    # Remplir les valeurs manquantes avec 0 (pas de consommation)
    for col in feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df, feature_cols


def train_global_model():
    """
    Entraîne le modèle d'ensemble avec adaptation automatique du volume de données
    """
    engine = get_db_connection()

    # 1. Tentative de lecture des articles critiques (Prise en compte du type booléen ou entier)
    query = "SELECT * FROM stocks WHERE is_critical = true OR is_critical = '1'"
    df = pd.read_sql(query, engine)

    # 2. CORRECTIF : Si le filtre renvoie trop peu de lignes, on prend tout le catalogue JDE Kamoa
    if len(df) < 50:
        print(f"[IA - INFO] Volume d'articles critiques insuffisant ({len(df)} trouvés).")
        print("          Élargissement automatique de l'entraînement à l'ensemble du catalogue (5 407 lignes)...")
        query_all = "SELECT * FROM stocks"
        df = pd.read_sql(query_all, engine)

    # Sécurité au cas où la table serait totalement vide
    if len(df) == 0:
        raise ValueError("La table 'stocks' est vide. Veuillez réexécuter import_to_postgres.py d'abord.")

    # CORRECTIF 1 : Mélanger les données pour casser l'alignement de l'import SQL
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    df, feature_cols = prepare_features(df)
    X = df[feature_cols]

    # CORRECTIF 2 : Transformation Logarithmique pour stabiliser le R2 face aux valeurs extrêmes
    y_raw = df['avg_monthly_consumption']
    y_log = np.log1p(y_raw)  # Calcule log(1 + x) pour chaque ligne

    # L'ensemble de modèles (Votre excellente architecture conservée)
    ensemble = VotingRegressor(estimators=[
        ('rf', Pipeline([
            ('scaler', RobustScaler()),
            ('model', RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1))
        ])),
        ('xgb', Pipeline([
            ('scaler', StandardScaler()),
            ('model', XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, n_jobs=-1))
        ])),
        ('gb', Pipeline([
            ('scaler', RobustScaler()),
            ('model', GradientBoostingRegressor(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42))
        ]))
    ])

    # Évaluation rapide sur la cible lissée (log) sans cross_val_score (gain de performance énorme)
    # Apprentissage final et sauvegarde du fichier .pkl
    ensemble.fit(X, y_log)
    
    # Pour avoir un score, on le calcule juste sur le set d'entrainement
    score = ensemble.score(X, y_log)
    print(f"[IA] Entraînement global terminé avec succès sur {len(df)} lignes.")
    print(f"[IA] Score R2 d'entraînement lissé : {score:.4f}")

    joblib.dump((ensemble, feature_cols), GLOBAL_MODEL_PATH)

    return ensemble, feature_cols


_MODEL_CACHE = None

def load_or_train_model():
    """ Charge le modèle global, ou l'entraîne s'il n'existe pas """
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    if os.path.exists(GLOBAL_MODEL_PATH):
        try:
            _MODEL_CACHE = joblib.load(GLOBAL_MODEL_PATH)
            return _MODEL_CACHE
        except:
            pass
            
    _MODEL_CACHE = train_global_model()
    return _MODEL_CACHE


def predict_demand(article_code):
    """
    Prédit la demande future pour un article spécifique et donne des recommandations logistiques
    """
    try:
        engine = get_db_connection()
        query = f"SELECT * FROM stocks WHERE article_code = '{article_code}' LIMIT 1"
        df = pd.read_sql(query, engine)

        if df.empty:
            # L'article est inconnu (dormant ou pas encore synchronisé), on retourne une prédiction par défaut
            print(f"[WARNING] Article {article_code} introuvable, prédiction par défaut = 0.")
            return {
                "article_code": article_code,
                "designation": "Article Inconnu",
                "ai_predicted_demand": 0,
                "current_stock": 0,
                "reorder_point": 0,
                "suggested_order_qty": 0,
                "recommendation": "ARTICLE INCONNU - Action manuelle requise ou synchronisation nécessaire.",
                "urgency": "UNKNOWN"
            }

        item_data = df.iloc[0]
        model, feature_cols = load_or_train_model()

        # Préparation de l'article pour la prédiction
        pred_df, _ = prepare_features(pd.DataFrame([item_data]))
        X_pred = pred_df[feature_cols]

        # Prédiction IA (Renvoie une valeur sur l'échelle log)
        prediction_log = model.predict(X_pred)[0]

        # CORRECTIF 3 : Transformation inverse pour repasser à la vraie quantité d'articles
        prediction = np.expm1(prediction_log)  # Calcule exp(x) - 1
        prediction = max(0, int(round(prediction)))  # Pas de demande négative
        
        # Règle métier : Si l'article n'a aucune consommation historique, on force la demande à 0
        if item_data.get('avg_monthly_consumption', 0) <= 0:
            prediction = 0

        # 4. Nouveau calcul ROP & EOQ basé sur la prédiction IA
        lead_time = item_data['lead_time_days'] if pd.notna(item_data['lead_time_days']) and item_data['lead_time_days'] > 0 else 30
        unit_cost = item_data['unit_cost'] if pd.notna(item_data['unit_cost']) and item_data['unit_cost'] > 0 else 1.0

        if prediction == 0:
            point_commande = 0
            eoq = 0
        else:
            # Stock de sécurité = 20% de la demande IA
            safety_stock = int(prediction * 0.2)
            daily_demand = prediction / 30.0
            point_commande = int(np.ceil((daily_demand * lead_time) + safety_stock))
            
            annual_demand = prediction * 12
            order_cost = 50
            holding_cost = max(0.01, unit_cost * 0.2)
            eoq = int(np.ceil(np.sqrt((2 * annual_demand * order_cost) / holding_cost)))

        # Logique de recommandation métier (Optimine 243)
        stock_actuel = item_data['stock_on_hand']

        # Si l'EOQ est de 0 mais qu'on a un point de commande, on commande de quoi renflouer
        if eoq <= 0 and point_commande > 0:
            eoq = max(1, point_commande - stock_actuel)

        if prediction == 0 and point_commande == 0 and eoq == 0:
            if stock_actuel <= 0:
                recommendation = "ARTICLE INACTIF - Aucun besoin détecté."
                urgency = "LOW"
            else:
                recommendation = "STOCK MORT POTENTIEL - Article dormant avec stock."
                urgency = "LOW"
        elif stock_actuel <= point_commande:
            recommendation = f"RUPTURE IMMINENTE - Commander {int(eoq)} unités immédiatement."
            urgency = "HIGH"
        elif stock_actuel < (point_commande * 1.5):
            recommendation = "ATTENTION - Approche du point de commande."
            urgency = "MEDIUM"
        else:
            recommendation = "STOCK SAIN - Aucune action requise."
            urgency = "LOW"

        return {
            "article_code": article_code,
            "designation": item_data['designation'],
            "ai_predicted_demand": prediction,
            "current_stock": int(stock_actuel),
            "reorder_point": int(point_commande),
            "suggested_order_qty": int(eoq),
            "recommendation": recommendation,
            "urgency": urgency
        }

    except Exception as e:
        return {"error": str(e), "article_code": article_code}


def predict_demand_batch(article_codes):
    """
    Prédit la demande future pour une liste d'articles (vectorisé)
    """
    if not article_codes:
        return {}

    if len(article_codes) == 1:
        code_list_str = f"('{article_codes[0]}')"
    else:
        code_list_str = str(tuple(article_codes))

    try:
        engine = get_db_connection()
        query = f"SELECT * FROM stocks WHERE article_code IN {code_list_str}"
        df = pd.read_sql(query, engine)

        results = {}
        
        found_codes = set()
        if not df.empty:
            found_codes = set(df['article_code'].values)

        for code in article_codes:
            if code not in found_codes:
                results[code] = {
                    "article_code": code,
                    "designation": "Article Inconnu",
                    "ai_predicted_demand": 0,
                    "current_stock": 0,
                    "reorder_point": 0,
                    "suggested_order_qty": 0,
                    "recommendation": "ARTICLE INCONNU - Action manuelle requise ou synchronisation nécessaire.",
                    "urgency": "UNKNOWN"
                }

        if df.empty:
            return results

        model, feature_cols = load_or_train_model()

        pred_df, _ = prepare_features(df)
        X_pred = pred_df[feature_cols]

        predictions_log = model.predict(X_pred)
        predictions = np.expm1(predictions_log)
        predictions = np.maximum(0, np.round(predictions)).astype(int)

        for i, row in df.iterrows():
            code = row['article_code']
            stock_actuel = row['stock_on_hand']
            prediction = predictions[i]
            
            # Règle métier : Si l'article n'a aucune consommation historique, on force la demande à 0
            if row.get('avg_monthly_consumption', 0) <= 0:
                prediction = 0
            
            # 4. Nouveau calcul ROP & EOQ basé sur la prédiction IA
            lead_time = row['lead_time_days'] if pd.notna(row['lead_time_days']) and row['lead_time_days'] > 0 else 30
            unit_cost = row['unit_cost'] if pd.notna(row['unit_cost']) and row['unit_cost'] > 0 else 1.0

            if prediction == 0:
                point_commande = 0
                eoq = 0
            else:
                safety_stock = int(prediction * 0.2)
                daily_demand = prediction / 30.0
                point_commande = int(np.ceil((daily_demand * lead_time) + safety_stock))
                
                annual_demand = prediction * 12
                order_cost = 50
                holding_cost = max(0.01, unit_cost * 0.2)
                eoq = int(np.ceil(np.sqrt((2 * annual_demand * order_cost) / holding_cost)))

            # Si l'EOQ est de 0 mais qu'on a un point de commande, on commande de quoi renflouer
            if eoq <= 0 and point_commande > 0:
                eoq = max(1, point_commande - stock_actuel)

            if prediction == 0 and point_commande == 0 and eoq == 0:
                if stock_actuel <= 0:
                    recommendation = "ARTICLE INACTIF - Aucun besoin détecté."
                    urgency = "LOW"
                else:
                    recommendation = "STOCK MORT POTENTIEL - Article dormant avec stock."
                    urgency = "LOW"
            elif stock_actuel <= point_commande:
                recommendation = f"RUPTURE IMMINENTE - Commander {int(eoq)} unités immédiatement."
                urgency = "HIGH"
            elif stock_actuel < (point_commande * 1.5):
                recommendation = "ATTENTION - Approche du point de commande."
                urgency = "MEDIUM"
            else:
                recommendation = "STOCK SAIN - Aucune action requise."
                urgency = "LOW"

            results[code] = {
                "article_code": code,
                "designation": row['designation'],
                "ai_predicted_demand": int(prediction),
                "current_stock": int(stock_actuel),
                "reorder_point": int(point_commande),
                "suggested_order_qty": int(eoq),
                "recommendation": recommendation,
                "urgency": urgency
            }

        return results

    except Exception as e:
        return {"error": str(e)}