from sqlalchemy import Column, Integer, Float, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()

class Stock(Base):
    __tablename__ = 'movements'

    id = Column(Integer, primary_key=True)
    article_id = Column(Integer, nullable=False)
    quantity = Column(Float, nullable=False)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    
    # Facteurs climatiques
    temperature = Column(Float, nullable=True)  # Température en °C
    humidity = Column(Float, nullable=True)     # Humidité en %
    rainfall = Column(Float, nullable=True)     # Précipitations en mm
    wind_speed = Column(Float, nullable=True)   # Vitesse du vent en km/h
    pressure = Column(Float, nullable=True)     # Pression atmosphérique en hPa
    
    # Facteurs économiques/temporels
    day_of_week = Column(Integer, nullable=True)  # 0-6 (lundi-dimanche)
    month = Column(Integer, nullable=True)        # 1-12
    is_holiday = Column(Integer, nullable=True)   # 0 ou 1

    def __repr__(self):
        return f"<Stock(article_id={self.article_id}, quantity={self.quantity}, temp={self.temperature}°C, humidity={self.humidity}%)>"