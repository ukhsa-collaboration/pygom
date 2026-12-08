"""
Calculate covariance matrix of population of particles.
"""

from .particle_distance import Distance
import numpy as np
from .data_classes import Population

class CovarianceMethod:
    """
    Calculate covariance matrix, sigma. This is either one
    global covariance matrix, or a matrix for each ancestor
    particle.
    """

    def __init__(self, covariance_regularisation: float=1e-8):
        self.covariance_regularisation = covariance_regularisation

    def prepare(self, population:Population, tolerance:float):
        """
        Cache objects we only want to calculate once.
        For now, this is just a was to pre-compute sigma TODO: what?

        Parameters
        ----------
        population : Population
            List of particle coordinates in parameter space
        tolerance: float
            Scalar threshold
        """
        pass

    def configure(self, unknowns):
        """
        TODO: what does this do
        """
        pass

    def get_sigma(self, ancestor_idx:int):
        """
        Get sigma. If no ancestor_idx specified, assumed to be global.

        Parameters
        ----------
        ancestor_idx : int
            Index of particle which is acting as a starting point
            for a particle in the next generation.
        """
        raise NotImplementedError

    def regularise_sigma(self, sigma):
        # Ensure symmetric
        sigma = (sigma + sigma.T) / 2

        eigvals = np.linalg.eigvalsh(sigma)
        min_eig = eigvals.min()

        if min_eig <= 0:
            sigma += np.eye(sigma.shape[0]) * (-min_eig + self.covariance_regularisation)

        return sigma


class GlobalCovariance(CovarianceMethod):
    """
    Global covariance matrix of entire particle population
    """

    def prepare(self, population:Population, tolerance:float):
        self._sigma = self._compute_global_covariances(population, tolerance)

    def _compute_global_covariances(self, population:Population, tolerance:float):
        sigma = np.cov(population.particles.T)
        sigma = self.regularise_sigma(sigma)

        return sigma

    def get_sigma(self, ancestor_idx:int):
        return self._sigma

class LocalCovariance(CovarianceMethod):
    """
    Covariance per particle via local method [citation]
    """

    def prepare(self, population:Population, tolerance:float):
        self._sigma_list = self._compute_local_covariances(population, tolerance)

    def _compute_local_covariances(self, population:Population, tolerance:float):
        """
        Find the covariance matrix of the M nearest particles to a specified particle
        """

        # Subset of particles with distance below tolerance threshold
        accepted_idx = population.distances < tolerance
        particles_tol = population.particles[accepted_idx]
        weights_tol = population.weights[accepted_idx]
        weights_tol = weights_tol / weights_tol.sum()       # re-normalise weights

        # Get covariance for each particle by assuming that it is at
        # the centre of the below-tolerance subset TODO: really?
        sigma_list = []
        for centre in population.particles:
            diff = particles_tol - centre
            sigma = np.einsum("ij,ik,i->jk", diff, diff, weights_tol)
            sigma = self.regularise_sigma(sigma)
            sigma_list.append(sigma)

        return sigma_list

    def get_sigma(self, ancestor_idx:int):
        return self._sigma_list[ancestor_idx]

class KNNCovariance(CovarianceMethod):
    """
    Covariance per particle, considering k nearest neighbours (KNN).

    Set of nearest neighbours depends on distance method being used.
    """

    def __init__(self, covariance_regularisation: float=1e-8, k: int|None=None, distance_method: Distance|None=None):

        super().__init__(covariance_regularisation)

        if distance_method is None:
            raise ValueError("Must set distance method")
        if k is None:
            raise ValueError("Must set value for k nearest neigbours")
        if k < 2:
            raise ValueError(f"k={k} must be >=2")

        self.distance_method = distance_method
        self.k = k

    def configure(self, unknowns):
        self.distance_method.configure(unknowns)

    def prepare(self, population:Population, tolerance:float):
        n_particles = len(population.particles)
        if self.k >= n_particles:
            raise ValueError(f"k={self.k} must be less than the number of particles ({n_particles})")

        self.distance_method.prepare(population.particles, population.weights)
        self._sigma_list = self._compute_local_covariances(population, tolerance)

    def _compute_local_covariances(self, population:Population, tolerance:float):
        """
        Find the covariance matrix of the k nearest particles to a specified particle
        """

        sigma_list = []
        for idx in range(len(population.particles)):
            nearest_neighbour_idx = self.distance_method.nearest_neighbours_idx(population.particles, idx, self.k)
            sigma = np.cov(population.particles[nearest_neighbour_idx].T)
            sigma = self.regularise_sigma(sigma)
            sigma_list.append(sigma)

        return sigma_list

    def get_sigma(self, ancestor_idx:int):
        return self._sigma_list[ancestor_idx]