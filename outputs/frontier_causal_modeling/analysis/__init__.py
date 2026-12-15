"""V6 comparisons with one macro weight per original test scene."""
from .baselines import DataModel, HeuristicModel, HumanModel
from .study import analyze

__all__ = ['DataModel', 'HeuristicModel', 'HumanModel', 'analyze']
