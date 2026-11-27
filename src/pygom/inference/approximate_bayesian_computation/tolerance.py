"""
Thinking about making tolerance a class, if we wish to incorporate
multiple ways to shrink tolerance per generation.
"""

import numpy as np

class Tolerance:

    def tolerance(weights):
        return NotImplementedError

class Quantile(Tolerance):

    def __init__(self, quantile):
        self.quantile = quantile

    def tolerance(self, weights, previous_tolerance):
        return np.quantile(weights, q=self.quantile)

class Geometric(Tolerance):

    def __init__(self, scaling_factor):
        self.scaling_factor = scaling_factor

    def tolerance(self, weights, previous_tolerance):
        return previous_tolerance * self.scaling_factor