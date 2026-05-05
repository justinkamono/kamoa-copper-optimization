from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from config import DATABASE_URI

_engine = None
_Session = None

def get_db_connection():
    global _engine, _Session
    if _engine is None:
        _engine = create_engine(DATABASE_URI)
        _Session = sessionmaker(bind=_engine)
    return _engine

def get_session():
    get_db_connection()  # Ensure initialized
    return _Session()