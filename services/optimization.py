from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
import pandas as pd
import numpy as np
import joblib
import os
from xgboost import XGBRegressor
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from database.connection import get_db_connection
from models.stock import Stock

MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

def prepare_features(df):
    """
    Prépare les features en gérant les valeurs manquantes et en créant des features dérivées
    """
    df = df.copy()
    
    # Features climatiques disponibles
    climate_features = ['temperature', 'humidity', 'rainfall', 'wind_speed', 'pressure']
    
    # Features temporelles
    temporal_features = ['day_of_week', 'month', 'is_holiday']
    
    # Remplir les valeurs manquantes avec la moyenne
    for col in climate_features:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())
    
    # Features dérivées
    if 'temperature' in df.columns:
        df['temp_squared'] = df['temperature'] ** 2
        df['temp_humidity_interaction'] = df['temperature'] * df['humidity'].fillna(0)
    
    if 'rainfall' in df.columns:
        df['has_rain'] = (df['rainfall'] > 0).astype(int)
    
    # Toutes les features
    all_features = climate_features + temporal_features + ['temp_squared', 'temp_humidity_interaction', 'has_rain']
    available_features = [f for f in all_features if f in df.columns]
    
    return df, available_features

def train_ensemble_model(df, article_id):
    """
    Entraîne un ensemble de modèles puissants avec validation croisée
    """
    df = df.copy()
    df = df.dropna(subset=['quantity'])
    
    if len(df) < 10:
        raise ValueError(f"Pas assez de données pour l'article {article_id}")
    
    # Préparer les features
    df, feature_cols = prepare_features(df)
    
    X = df[feature_cols]
    y = df['quantity']
    
    # Nettoyage des données
    X = X.fillna(X.mean())
    y = y[~y.isna()]
    X = X.loc[y.index]
    
    if len(X) == 0:
        raise ValueError("Aucune donnée valide après nettoyage")
    
    # Créer l'ensemble de modèles
    ensemble = VotingRegressor(estimators=[
        ('rf', Pipeline([
            ('scaler', RobustScaler()),
            ('model', RandomForestRegressor(
                n_estimators=300,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ])),
        ('xgb', Pipeline([
            ('scaler', RobustScaler()),
            ('model', XGBRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            ))
        ])),
        ('gb', Pipeline([
            ('scaler', RobustScaler()),
            ('model', GradientBoostingRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=42
            ))
        ]))
    ])
    
    # Validation croisée
    cv_scores = cross_val_score(ensemble, X, y, cv=5, scoring='r2')
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    # Entraînement final
    ensemble.fit(X, y)
    
    # Sauvegarder le modèle
    model_path = f"{MODEL_DIR}/model_article_{article_id}.pkl"
    joblib.dump(ensemble, model_path)
    
    return ensemble, feature_cols, cv_scores.mean()

def load_or_train_model(article_id):
    """
    Charge le modèle sauvegardé ou l'entraîne s'il n'existe pas
    """
    model_path = f"{MODEL_DIR}/model_article_{article_id}.pkl"
    
    # Charger s'il existe et est récent
    if os.path.exists(model_path):
        try:
            model, feature_cols = joblib.load(model_path)
            return model, feature_cols
        except:
            pass
    
    # Sinon, entraîner
    engine = get_db_connection()
    query = f"SELECT * FROM movements WHERE article_id = {article_id}"
    df = pd.read_sql(query, engine)
    
    model, feature_cols, _ = train_ensemble_model(df, article_id)
    return model, feature_cols

def predict_demand(article_id, temperature=None, humidity=None, rainfall=None, 
                   wind_speed=None, pressure=None, day_of_week=None, month=None, is_holiday=0):
    """
    Prédit la demande en tenant compte des facteurs climatiques et temporels
    """
    try:
        # Charger ou entraîner le modèle
        engine = get_db_connection()
        query = f"SELECT * FROM movements WHERE article_id = {article_id}"
        df = pd.read_sql(query, engine)
        
        if len(df) < 10:
            return {
                "error": "Données insuffisantes pour faire une prédiction fiable",
                "min_required": 10,
                "available": len(df)
            }
        
        model, feature_cols = load_or_train_model(article_id)
        
        # Créer le dernier point de données avec les facteurs climatiques
        last_point = df.iloc[-1].copy()
        
        # Ajouter les facteurs climatiques fournis
        if temperature is not None:
            last_point['temperature'] = temperature
        if humidity is not None:
            last_point['humidity'] = humidity
        if rainfall is not None:
            last_point['rainfall'] = rainfall
        if wind_speed is not None:
            last_point['wind_speed'] = wind_speed
        if pressure is not None:
            last_point['pressure'] = pressure
        if day_of_week is not None:
            last_point['day_of_week'] = day_of_week
        if month is not None:
            last_point['month'] = month
        if is_holiday is not None:
            last_point['is_holiday'] = is_holiday
        
        # Préparer les données pour la prédiction
        pred_df = pd.DataFrame([last_point])
        pred_df, _ = prepare_features(pred_df)
        X_pred = pred_df[feature_cols].fillna(pred_df[feature_cols].mean())
        
        # Faire la prédiction
        prediction = model.predict(X_pred)[0]
        
        # Score de confiance
        confidence = model.score(df[feature_cols].fillna(df[feature_cols].mean()), df['quantity'])
        confidence = max(0.0, min(1.0, float(confidence)))
        
        # Recommandation basée sur la prédiction
        mean_demand = df['quantity'].mean()
        std_demand = df['quantity'].std()
        
        if prediction > mean_demand + std_demand:
            recommendation = "🔴 AUGMENTER STOCK - Demande très élevée"
            urgency = "HIGH"
        elif prediction > mean_demand:
            recommendation = "🟡 AUGMENTER STOCK - Demande élevée"
            urgency = "MEDIUM"
        else:
            recommendation = "🟢 STOCK NORMAL - Demande stable"
            urgency = "LOW"
        
        return {
            "article_id": article_id,
            "predicted_demand": round(prediction, 2),
            "confidence_score": round(confidence, 4),
            "recommendation": recommendation,
            "urgency": urgency,
            "average_demand": round(mean_demand, 2),
            "std_deviation": round(std_demand, 2),
            "factors_considered": {
                "temperature": temperature,
                "humidity": humidity,
                "rainfall": rainfall,
                "wind_speed": wind_speed,
                "pressure": pressure,
                "day_of_week": day_of_week,
                "month": month,
                "is_holiday": bool(is_holiday)
            }
        }
        
    except Exception as e:
        return {
            "error": str(e),
            "article_id": article_id
        }