from dotenv import load_dotenv
import os

load_dotenv()

class Config:
    DEBUG = os.getenv('FLASK_DEBUG', default=True)
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL', default='mysql+mysqlconnector://user:password@localhost/stock_db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SECRET_KEY = os.getenv('SECRET_KEY', default='your_secret_key')

# For backward compatibility
DATABASE_URI = Config.SQLALCHEMY_DATABASE_URI
DATABASE_URI = "postgresql://postgres:justin@localhost:5432/stock_db"