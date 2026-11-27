"""
Data classes shared across ABC files
"""

from dataclasses import dataclass
import numpy as np

@dataclass
class Population:
    """
    Stores information about the collection of ABC particles
    """
    predictions: list                       # Predictions for each of the observables, length = (n_target)
    particles: np.ndarray                   # Parameter values for each particle, shape = (n_particle, n_param)
    errors: np.ndarray                      # Errors for each of the targets, shape = (n_particle, n_target)
    distances: np.ndarray                   # Objective function of each particle, shape = (n_particle)
    weights: np.ndarray                     # Weight of each particle, shape = (n_particle)

@dataclass
class Generation:
    """
    Stores information about each generation of the ABC.
    Mostly particle population and metadata.
    """
    population: Population                  # Population of particles
    generation_number: int                  # ABC generation, starting at 0th
    out_of_bounds_rejections: int           # Number of times a proposed particle is rejected due to being in invalid region of parameter space
    rejection_rate_bounds: float            # Rate at which out_of_bounds_rejections occur TODO: could be derived property
    above_tolerance_rejections: int         # Number of times a proposed particle is rejected due to distance being above tolerance threshold
    rejection_rate_tolerance: float         # Rate at which above_tolerance_rejections occur
    attempts: int                           # Total number of attempts taken to generate ful set of accepted particles
    tolerance: float                        # Tolerance for this generation
    ess: float                              # Effective Sample Size