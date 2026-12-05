"""One place that knows where the project root is, so scripts can live in src/ or app/."""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
