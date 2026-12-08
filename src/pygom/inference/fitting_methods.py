import numpy as np
from .fitting_problem_spec import FittingProblem
from dataclasses import dataclass
from ..model._model_errors import InputError
from .fitting_problem_spec import ModelVariables, UnknownSpec

# TODO:
# 1) Ability to set constraints, e.g. beta / gamma > 1
# 2) Full separate method spec
# 3) Improve model output class
# 4) Setting parameters in model via dunder is misleading
# 5) Fit via param transforms (recovery period instead of gamma, log(x) insted of x)
# 6) Make a copy pygom model

# ---------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------

@dataclass
class ObjectiveResult:
    """
    Output of objective function
    """
    target_errors: list[float]
    target_predictions: list            # cached predictions for post-visualisation purposes

@dataclass
class MethodSpec:
    """
    Parameters for the specific method (ABC, MLE etc...)
    """
    pass

@dataclass
class FitResult:
    """
    Output of fitting
    """
    pass

class FittingMethod:
    """
    Execute a specific optimisation or inference algorithm.
    """

    def __init__(self, fitting_problem:FittingProblem, method_spec:MethodSpec):

        # fitting problem specs
        self._fitting_problem = fitting_problem         # TODO: duplicate information storage, maybe want string rep of model
        self._model = fitting_problem.model             # TODO: take copy() or model instead
        self._simulator = fitting_problem.simulator
        self._obserable_spec = fitting_problem.observables
        self._unknowns = fitting_problem.unknowns

        # method specs
        self._method_spec = method_spec

        # Unknown parameters and initial conditions are to be proposed
        # in a single list, theta, we need to unambiguously set
        # the order in which the unknowns appear in this list.

        # IDs
        self._unknown_parameter_ids = list(self._unknowns.parameters)
        self._unknown_initial_condition_ids = list(self._unknowns.initial_conditions)

        # Declare the order of unknowns
        self._all_unknown_id = self._unknown_parameter_ids + self._unknown_initial_condition_ids

        # List of specifications in order
        self._all_unknown = self._unknowns.parameters | self._unknowns.initial_conditions
        self._all_unknown_spec = [
            self._all_unknown[id]
            for id in self._all_unknown_id
        ]

        # Counts of unknown parameters and initial conditions
        self.n_unknown_parameters = len(self._unknown_parameter_ids)
        self.n_unknown_initial_conditions = len(self._unknown_initial_condition_ids)
        self.n_unknowns = self.n_unknown_parameters + self.n_unknown_initial_conditions

        # Fixed and resolved variables
        self._fixed = fitting_problem.fixed
        self._resolvers = fitting_problem.resolvers

    def _unpack_theta(self, theta):
        """
        Safely unpack unknown variables from list, theta, to dict which
        can then be used to parameterise and/or initialise the model
        """
        
        ## Parameters ##
        known_parameters = self._fixed.parameters

        unknown_parameters = {
            parameter_id: value
            for parameter_id, value
            in zip(self._unknown_parameter_ids, theta[:self.n_unknown_parameters])
        }

        parameters = known_parameters | unknown_parameters

        ## Initial statess ##
        known_states = self._fixed.initial_conditions

        unknown_states = {
            state_id: value
            for state_id, value
            in zip(self._unknown_initial_condition_ids, theta[self.n_unknown_parameters:])
        }

        states = known_states | unknown_states

        ## Resolve ##
        for resolver in self._resolvers:
            # ics = dict()
            # for k, v in states.items():
            #     ics[f"{k}(0)"] = v
            # resolved = resolver.resolve(parameters|ics)

            resolved = resolver.package_out(parameters|states)

            parameters = parameters | resolved.parameters
            states = states | resolved.initial_conditions

        return ModelVariables(
            parameters=parameters,
            initial_conditions=states
        )


    def _configure_model(self, theta):
        """
        Parameterise and initialise the model, so that it is ready for simulation
        """

        model_vars = self._unpack_theta(theta)

        # TODO: change from dunder method to model.set_parameters()-like function?
        self._model.parameters = model_vars.parameters
        self._model.initial_states = model_vars.initial_conditions

        return self._model

    def _objective(self, theta):
        """
        Parameterise model with trial parameters, theta, and simulate.
        From this realisation, cache observable predictions and calculate errors.
        """
        sim = self._simulator.simulate(self._configure_model(theta))

        # loss = 0

        obs_predictions = []
        obs_errors = []

        for observable in self._obserable_spec:

            # Record predictions to visually compare with data later
            prediction = observable.evaluate(sim)
            obs_predictions.append(prediction)            # store posterior models : TODO: may be expensive

            # Cache all target distances before calculating loss
            # We may need to normalise the different target dimensions
            obs_errors.append(observable.error_model.evaluate(observable.value, prediction))

        return ObjectiveResult(
            target_errors=obs_errors,
            target_predictions=obs_predictions
        )

    def fit(self) -> FitResult:
        """
        Overloaded by child class.
        """
        raise NotImplementedError

# ---------------------------------------------------------------------
# ABC
# ---------------------------------------------------------------------

from .approximate_bayesian_computation.abc import ABC, Generation

@dataclass
class ABCMethodSpec(MethodSpec):
    n_particles: int
    quantile: float
    initial_tolerance: float=np.inf
    aggregator_method: str="euclidean"
    target_scales: list|None=None
    aggregator_regularisation: float|None=1e-10
    covariance_method: str="global"
    distance_method: str|None = None
    k: int|None = None
    parameter_scales: list|None=None
    covariance_regularisation: float|None=1e-10
    max_attempts: int=1_000_000
    # rng: np.random.Generator|None = None
    seed: int = 123

    def __post_init__(self):
        if self.aggregator_method.lower()=="scaled":
            if self.target_scales is None:
                raise(ValueError("Need to specify target scales for scaled aggregator method"))

@dataclass
class ABCResult(FitResult):
    """
    Output of fitting

    TODO: check these outputs
    """
    fitting_problem: FittingProblem     # forms part of output
    ids: list[str]
    specs: list[UnknownSpec]
    generations: list[Generation]

class ABCFit(FittingMethod):

    def __init__(self, fitting_problem:FittingProblem, method_spec:MethodSpec):

        super().__init__(fitting_problem, method_spec)

        self.solver = ABC(
            n_particles=self._method_spec.n_particles,
            quantile=self._method_spec.quantile,
            initial_tolerance=self._method_spec.initial_tolerance,
            max_attempts=self._method_spec.max_attempts,
            # distance aggregation
            aggregator_method=self._method_spec.aggregator_method,
            target_scales=self._method_spec.target_scales,
            aggregator_regularisation=self._method_spec.aggregator_regularisation,
            # covariance options
            covariance_method=self._method_spec.covariance_method,
            ## nearest neighbour options
            distance_method=self._method_spec.distance_method,
            k=self._method_spec.k,
            parameter_scales=self._method_spec.parameter_scales,
            covariance_regularisation=self._method_spec.covariance_regularisation,
            # rng and progress
            rng=np.random.default_rng(self._method_spec.seed),
            # parallel
            n_workers=None,             # TODO: user needs to be able to set parallelisation somehow
            batch_size=32
        )
    
    def fit(self, n_generations, progress=True, previous_generations=None):

        out = self.solver.refine_posterior(
            objective=self._objective,
            unknowns=self._all_unknown_spec,
            n_generations=n_generations,
            previous_generations=previous_generations,
            progress=progress
        )

        return ABCResult(
            fitting_problem=self._fitting_problem,
            ids=self._all_unknown_id,
            specs=self._all_unknown_spec,
            generations=out
        )
    
# ---------------------------------------------------------------------
# MLE
# ---------------------------------------------------------------------

# TODO: add CI estimates to MLE

from scipy.optimize import minimize

@dataclass
class MLEMethodSpec(MethodSpec):
    method: str='BFGS'
    tol: float|None = None
    options: dict|None = None

    def __post_init__(self):
        if self.method in ['dogleg', 'trust-ncg', 'trust-krylov', 'trust-exact']:
            raise(InputError("Cannot currently provide Jacobian to these methods"))

@dataclass
class MLEResult(FitResult):
    """
    Output of fitting
    """
    parameters: dict
    initial_conditions: dict
    success: bool
    loss: float

class MLEFit(FittingMethod):
    def __init__(self, fitting_problem:FittingProblem, method_spec:MethodSpec):
        super().__init__(fitting_problem, method_spec)

        if self._simulator.is_stochastic:
            raise(InputError("Stochastic objective used within deterministic optimiser."))

    def _objective_loss(self, theta):
        """
        Calculate loss, given trial parameters
        """
        
        loss, predicted = self._objective(theta)

        return loss

    def fit(self):
        """
        Optimise loss function to obtain MLE parameters and/or initial states
        """

        x0 = []
        bounds = []
        for u in self._all_unknowns:
            x0.append(u.initial_guess)
            bounds.append( (u.lower, u.upper) )

        res = minimize(
            fun=self._objective_loss,
            x0=x0,
            bounds=bounds
        )

        model_vars = self._unpack_theta(res.x)

        return MLEResult(
            parameters=model_vars.parameters,
            initial_conditions=model_vars.initial_conditions,
            success=res.success,
            loss=res.fun
        )

# ---------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------

def build_fitter(
        fitting_problem,
        fitting_method,
        ## ABC ##
        n_particles=100,
        quantile=0.5,
        initial_tolerance=np.inf,
        max_attempts=1_000_000,
        aggregator_method="euclidean",
        target_scales=None,
        aggregator_regularisation=None,
        covariance_method= "global",
        distance_method = None,
        k = None,
        parameter_scales=None,
        covariance_regularisation=None,
        seed = None,
        n_workers=None,
        batch_size=32,
        ## MLE ##
        method='BFGS',
        tol=None,
        options=None
) -> FittingMethod:
    """
    Build the fitter: TODO: better name than fitter?
    """
    if fitting_method.lower()=="abc":
        method_spec = ABCMethodSpec(
            n_particles=n_particles,
            quantile=quantile,
            initial_tolerance=initial_tolerance,
            aggregator_method=aggregator_method,
            target_scales=target_scales,
            aggregator_regularisation=aggregator_regularisation,
            covariance_method=covariance_method,
            distance_method=distance_method,
            k=k,
            parameter_scales=parameter_scales,
            covariance_regularisation=covariance_regularisation,
            max_attempts=max_attempts,
            seed=seed
        )

        fitter = ABCFit(fitting_problem, method_spec)

    elif fitting_method.lower()=="mle":
        method_spec = MLEMethodSpec(
            method=method,
            tol=tol,
            options=options
        )
        fitter = MLEFit(fitting_problem, method_spec)

    return fitter