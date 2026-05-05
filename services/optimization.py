from sklearn.ensemble import RandomForestRegressor
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from src.database.connection import get_db_connection
from src.models.stock import Stock

def prepare_data(article_id):
    engine = get_db_connection()
    query = f"SELECT * FROM movements WHERE article_id = {article_id}"
    df = pd.read_sql(query, engine)
    return df

def train_model(df):
    X = df[['feature1', 'feature2', 'feature3']]  # Replace with actual feature names
    y = df['target']  # Replace with actual target variable name
    model = RandomForestRegressor()
    model.fit(X, y)
    return model

def predict_demand(article_id):
    df = prepare_data(article_id)
    model = train_model(df)
    last_data_point = df.iloc[-1][['feature1', 'feature2', 'feature3']]  # Replace with actual feature names
    prediction = model.predict([last_data_point])[0]
    confidence_score = model.score(df[['feature1', 'feature2', 'feature3']], df['target'])  # Replace with actual feature names and target variable
    recommendation = "Increase production" if prediction > df['target'].mean() else "Maintain current production"
    
    return {
        "predicted_demand": prediction,
        "confidence_score": confidence_score,
        "recommendation": recommendation
    }