from flask import Blueprint
import sys
import os

# Ajouter le chemin parent pour les imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

routes_bp = Blueprint('routes', __name__)

from .prediction import *  # Importing all routes from prediction.py