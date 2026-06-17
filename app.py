import os
import math
import logging
import pandas as pd
import numpy as np
from flask import Flask, jsonify, request
from sqlalchemy import create_engine, text
from sqlalchemy.orm import scoped_session, sessionmaker
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime
from dotenv import load_dotenv
import sys

# Ajouter le répertoire src pour les imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Chargement des variables d'environnement
load_dotenv()

# Chargement des variables d'environnement
load_dotenv()

app = Flask(__name__)

# Configuration de la base de données
DB_URL = os.getenv('DATABASE_URL', os.getenv('DB_URL', 'mysql+mysqlconnector://root:@localhost/stock_db'))
engine = create_engine(DB_URL, pool_recycle=3600)
db_session = scoped_session(sessionmaker(bind=engine))

# Rendre db_session accessible via l'objet app
app.db_session = db_session

# Configuration du logging (pour voir les erreurs dans la console)
logging.basicConfig(level=logging.INFO)

# Import et enregistrement des blueprints
from routes.prediction import prediction_bp
app.register_blueprint(prediction_bp)

def calculate_eoq(annual_demand, unit_cost):
    """ Formule de Wilson optimisée """
    if unit_cost <= 0 or annual_demand <= 0:
        return 0
    s = 50  # Coût de passation d'une commande
    h = unit_cost * 0.2  # Coût de possession (20% du prix unitaire)
    return int(math.sqrt((2 * annual_demand * s) / h))

@app.teardown_appcontext
def shutdown_session(exception=None):
    db_session.remove()

@app.route('/health')
def health():
    return jsonify({"status": "online", "timestamp": datetime.now().isoformat()})

def get_ai_prediction(article_id):
    try:
        # 1. Extraction des données avec gestion d'erreurs
        query = text("""
            SELECT m.quantity, m.transaction_date, m.production_tonnage, a.unit_price, a.lead_time_days
            FROM movements m
            JOIN articles a ON m.article_id = a.id
            WHERE m.article_id = :article_id
            ORDER BY m.transaction_date ASC
        """)
        
        df = pd.read_sql(query, con=engine, params={'article_id': article_id})

        if df.empty:
            return None, "Article non trouvé ou aucun mouvement enregistré."

        if len(df) < 5:
            return None, "Données insuffisantes (minimum 5 mouvements requis)."

        # 2. Nettoyage et Préparation
        df['unit_price'] = df['unit_price'].fillna(0)
        df['lead_time_days'] = df['lead_time_days'].fillna(1) # Défaut 1 jour
        df['production_tonnage'] = df['production_tonnage'].fillna(df['production_tonnage'].mean())
        
        unit_price = float(df['unit_price'].iloc[0])
        lead_time = int(df['lead_time_days'].iloc[0])

        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        df['month'] = df['transaction_date'].dt.month
        
        # On utilise la valeur absolue car une sortie de stock est souvent négative en DB
        X = df[['month', 'production_tonnage']]
        y = df['quantity'].abs()

        # 3. Entraînement du modèle
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)

        # 4. Prévision pour le mois prochain
        current_month = datetime.now().month
        next_month = current_month + 1 if current_month < 12 else 1
        avg_production = df['production_tonnage'].mean()
        
        prediction_input = pd.DataFrame([[next_month, avg_production]], columns=['month', 'production_tonnage'])
        predicted_demand = float(model.predict(prediction_input)[0])
        
        # 5. Calcul des indicateurs de stock
        # Stock de sécurité (basé sur 20% de la conso prévue)
        safety_stock = int(predicted_demand * 0.2)
        
        # Point de commande (Consommation durant le délai de livraison + Stock de sécurité)
        daily_demand = predicted_demand / 30
        reorder_point = int((daily_demand * lead_time) + safety_stock)
        
        # Quantité économique (EOQ) sur base annuelle
        eoq = calculate_eoq(predicted_demand * 12, unit_cost)

        confidence_score = float(model.score(X, y))
        confidence_score = max(0.0, min(1.0, confidence_score))

        return {
            "article_id": article_id,
            "predicted_demand_next_month": round(predicted_demand, 2),
            "safety_stock": safety_stock,
            "reorder_point": reorder_point,
            "suggested_eoq": eoq,
            "model_confidence": round(confidence_score, 2),
            "confidence_score": round(confidence_score, 2)
        }, "Success"

    except Exception as e:
        logging.error(f"Erreur lors de la prédiction pour l'article {article_id}: {str(e)}")
        return None, "Erreur interne lors du calcul."

@app.route('/predict/<int:article_id>', methods=['GET'])
def predict(article_id):
    result, message = get_ai_prediction(article_id)
    if result is None:
        return jsonify({"error": True, "message": message}), 400
    
    return jsonify({
        "error": False,
        "results": result,
        "message": message
    })

if __name__ == '__main__':
    # Utiliser 0.0.0.0 pour permettre l'accès depuis WSL ou un autre appareil du réseau
    app.run(host="0.0.0.0", port=5000, debug=True)