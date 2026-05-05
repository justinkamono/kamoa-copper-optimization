from sqlalchemy import Column, Integer, Float, String
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

class Stock(Base):
    __tablename__ = 'movements'

    id = Column(Integer, primary_key=True)
    article_id = Column(Integer, nullable=False)
    quantity = Column(Float, nullable=False)
    timestamp = Column(String, nullable=False)  # Consider using DateTime for actual timestamps

    def __repr__(self):
        return f"<Stock(article_id={self.article_id}, quantity={self.quantity}, timestamp={self.timestamp})>"