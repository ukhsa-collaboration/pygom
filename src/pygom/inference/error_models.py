"""
Error models
"""
import numpy as np

###############################
# Error (distance) models
###############################

class ErrorModel:
    """
    Observed vs predicted error function
    """
    def evaluate(self, observed: float|np.ndarray, predicted: float|np.ndarray) -> float:
        """
        Overloaded by child classes
        """
        raise NotImplementedError

class RelativeSquaredError(ErrorModel):
    def evaluate(self, observed, predicted):

        observed = np.asarray(observed)
        predicted = np.asarray(predicted)

        rel_err = (predicted - observed) / np.maximum(np.abs(observed), 1e-8)

        return np.sqrt(np.mean(rel_err**2))

class AbsoluteSquaredError(ErrorModel):
    def evaluate(self, observed, predicted):

        observed = np.asarray(observed)
        predicted = np.asarray(predicted)

        err = predicted - observed

        return np.sqrt(np.mean(err**2))


###############################
# Likelihood models
###############################

# class LikelihoodModel:
#     def log_likelihood(self, observed, predicted):

# from scipy.stats import binom

# class BinomialLikelihood(ErrorModel):

#     def __init__(self, n_trials):
#         self.n_trials = n_trials

#     def evaluate(self, observed, predicted):

#         observed = np.asarray(observed)
#         predicted = np.asarray(predicted)

#         return -np.sum(
#             binom.logpmf(
#                 observed,
#                 self.n_trials,
#                 predicted
#             )
#         )

from scipy.stats import poisson

class PoissonError(ErrorModel):

    def evaluate(self, observed, predicted):

        observed = np.asarray(observed)
        predicted = np.asarray(predicted)

        return -np.sum(
            poisson.logpmf(
                observed,
                np.maximum(predicted, 1e-12)        # ensure positive
            )
        )


ERROR_MAP = {
    'rel_sq': RelativeSquaredError(),
    'abs_sq': AbsoluteSquaredError(),
    'poisson': PoissonError()
}