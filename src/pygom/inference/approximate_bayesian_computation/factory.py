"""
Factory to take user input and construct:
- particle distance and covariance classes
- target error aggregation class
"""

# TODO: Advanced users may want to construct the classes themselves and
#       bypass the factory. Need to let the factory know if it receiving
#       finished products to leave them as they are.

from dataclasses import dataclass
import warnings

from .particle_distance import Distance, EuclidDistance, ScaledDistance, MahalanobisDistance
from .covariance import CovarianceMethod, GlobalCovariance, LocalCovariance, KNNCovariance
from .target_aggregator import ObjectiveDistanceAggregator, ScaledEuclideanAggregator, EuclideanAggregator, MahalanobisAggregator

def validate_options(SPECS, module, method, kwargs):
    """
    Raise error if required arguments are missing and warning
    if unused arguments are supplied
    """
    spec = SPECS[method]

    supplied = {
        name
        for name, value in kwargs.items()
        if value is not None
    }

    missing = spec.required - supplied
    if missing:
        raise TypeError(f"{module}='{method}' requires {sorted(missing)}")

    unused = supplied - spec.required - spec.optional
    if unused:
        warnings.warn(f"Arguments {sorted(unused)} ignored for {module}='{method}'")

@dataclass
class MethodSpec:
    required: set
    optional: set

#############################################
# Particle distance
#############################################

DISTANCE_SPECS = {
    "euclidean": MethodSpec(
        required=set(),
        optional=set()
    ),
    "scaled": MethodSpec(
        required={"lengthscales"},
        optional=set()
    ),
    "mahalanobis": MethodSpec(
        required=set(),
        optional={"regularisation"}
    )
}

def build_distance(
    distance_method,
    *,
    lengthscales=None,
    regularisation=None
) -> Distance:

    validate_options(DISTANCE_SPECS, "distance", distance_method, {"lengthscales": lengthscales, "regularisation": regularisation})

    if distance_method == "euclidean":
        return EuclidDistance()

    if distance_method == "scaled":
        return ScaledDistance(
            lengthscales=lengthscales
        )

    if distance_method == "mahalanobis":

        if regularisation is None:
            regularisation = 1e-10

        return MahalanobisDistance(
            regularisation=regularisation
        )

    raise ValueError(
        f"Unknown distance '{distance_method}'"
    )

#############################################
# Particle covariance
#############################################

COVARIANCE_SPECS = {
    "global": MethodSpec(
        required=set(),
        optional=set()
    ),
    "local": MethodSpec(
        required=set(),
        optional=set()
    ),
    "knn": MethodSpec(
        required={"k", "distance"},
        optional=set()
    )
}

def build_covariance(
    covariance_method,
    *,
    k=None,
    distance_method=None,
    lengthscales=None,
    covariance_regularisation=None,
    distance_regularisation=None
) -> CovarianceMethod:

    validate_options(COVARIANCE_SPECS, "covariance", covariance_method, {"k": k, "distance": distance_method})

    if covariance_regularisation is None:
        covariance_regularisation = 1e-8

    if covariance_method == "global":
        return GlobalCovariance(covariance_regularisation=covariance_regularisation)

    if covariance_method == "local":
        return LocalCovariance(covariance_regularisation=covariance_regularisation)

    if covariance_method == "knn":

        distance_method = build_distance(
            distance_method=distance_method,
            lengthscales=lengthscales,
            regularisation=distance_regularisation
        )

        return KNNCovariance(
            covariance_regularisation=covariance_regularisation,
            k=k,
            distance_method=distance_method
        )

    raise ValueError(
        f"Unknown covariance '{covariance_method}'"
    )


#############################################
# Target error aggregation
#############################################

AGGREGATOR_SPECS = {
    "euclidean": MethodSpec(
        required=set(),
        optional=set()
    ),
    "scaled": MethodSpec(
        required={"scales"},
        optional=set()
    ),
    "mahalanobis": MethodSpec(
        required=set(),
        optional={"regularisation"}
    )
}


def build_aggregator(
    aggregator_method,
    *,
    scales=None,
    regularisation=None
) -> ObjectiveDistanceAggregator:

    validate_options(AGGREGATOR_SPECS, "aggregator", aggregator_method, {"scales": scales, "regularisation": regularisation})

    if aggregator_method == "euclidean":
        return EuclideanAggregator()

    if aggregator_method == "scaled":
        return ScaledEuclideanAggregator(
            scales=scales
        )

    if aggregator_method == "mahalanobis":
        if regularisation is None:
            regularisation = 1e-10
        return MahalanobisAggregator(
            regularisation=regularisation
        )

    raise ValueError(
        f"Unknown aggregator method '{aggregator_method}'"
    )
