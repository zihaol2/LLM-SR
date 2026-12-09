"""MechGraph: mechanism-guided symbolic discovery for PDEs and ODEs."""
from .config import SearchConfig
from .data import Trajectory
from .search import MechGraphSearcher, SearchResult

__version__ = "0.1.0"
__all__ = ["MechGraphSearcher", "SearchConfig", "SearchResult", "Trajectory"]
