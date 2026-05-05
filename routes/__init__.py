from flask import Blueprint

routes_bp = Blueprint('routes', __name__)

from .prediction import *  # Importing all routes from prediction.py