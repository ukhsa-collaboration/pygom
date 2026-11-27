"""
Aggregation of multiple targets errors into one scalar value
"""

import numpy as np

class ObjectiveDistanceAggregator:
    """
    Combine multiple targets into a scalar value

    This may involve rescaling targets of disparate scales
    """

    # Does the method require information to dymanically update it's
    # attributes?
    requires_calibration = False

    def prepare(self, error_vectors, weights=None):
        """
        Perform any prerequisite calculations

        Parameters
        ----------
        error_vectors : numpy.ndarray
            Shape (n_particles, n_target), this gives the errors for each
            target for each particle.
        """
        pass

    def evaluate(self, error_vector):
        """
        For one particle, combine errors from multiple targets into a scalar value
    
        Parameters
        ----------
        error_vector : numpy.ndarray
            Shape (n_target), this gives the errors for each target for
            a single particle.
        """
        raise NotImplementedError

class EuclideanAggregator(ObjectiveDistanceAggregator):
    """
    Errors, err_i, combine via Euclidean distance:

    err = sqrt( Σ_i (err_i)^2 )

    Usually not a good idea if targets have different dimensions and/or magnitudes
    """
    def evaluate(self, error_vector):
        return np.sqrt(error_vector @ error_vector)

class ScaledEuclideanAggregator(ObjectiveDistanceAggregator):
    """
    Each target error, err_i, is scaled by a characteristic scale, scale_i.
    Scaled error is then Euclidean distance in these normalised units

    err = sqrt( Σ_i (err_i/scale_i)^2 )

    User needs to supply typical scales beforehand, which may not be obvious.
    """
    def __init__(self, scales):
        if isinstance(scales, list):
            scales = np.asarray(scales)
        if not isinstance(scales, np.ndarray):
            raise(ValueError(f"Scales must be data type 'list' or 'np.ndarray', received '{type(scales)}'"))

        self.scales = scales

    def evaluate(self, error_vector):
        normalised_error = error_vector / self.scales

        return np.sqrt(normalised_error @ normalised_error)

class MahalanobisAggregator(ObjectiveDistanceAggregator):
    """
    Errors combine using the weighted covariance
    of the current particle population.

    err = sqrt( (errs)^T Σ^{-1} (errs) ),

    where errs is the error vector and Σ^{-1} the inverse covariance matrix.

    This method does not require user input, but it will potentially result in
    different error scaling between generations
    """

    requires_calibration = True

    def __init__(self, regularisation=1e-10):
        self.regularisation = regularisation
        self._inv_cov = None

    def prepare(self, error_vectors, weights=None):
        """
        Estimate covariance and cache its inverse.
        """
        if weights is None:
            cov = np.cov(error_vectors.T)
        else:
            weights = weights / weights.sum()   # just in case not normalised
            mean = np.average(error_vectors, axis=0, weights=weights)
            centred = error_vectors - mean
            cov = np.einsum("i,ij,ik->jk", weights, centred, centred)

        # numerical stabilisation
        cov += self.regularisation * np.eye(cov.shape[0])
        self._inv_cov = np.linalg.inv(cov)

    def evaluate(self, error_vector):
        if self._inv_cov is None:
            raise(RuntimeError("prepare() must have been called previously"))
        
        return np.sqrt(error_vector @ self._inv_cov @ error_vector)