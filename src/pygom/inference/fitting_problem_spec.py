# TODO:
# 1) observation-to-simulation time alignment (time is special in ODEs, so should be simple)
# 2) Allow for calculating some parameters / ICs pre simulation "derived knowns"
# 3) Support for splines?

# TODO: event names
# TODO: MLE
# TODO: functionality to compare models
# TODO: stochastic solvers with unknown ICS, need them to be integer

"""
Data classes to specify the inference problem to be solved
"""

from dataclasses import dataclass, field
import numpy as np
from ..model.pygom_model import Model
from ..simulation.src.simulation.data_classes import SimulationResult
from .priors import Prior, UniformPrior
from .error_models import ErrorModel
from dataclasses import dataclass
from collections.abc import Callable
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Observables
# ---------------------------------------------------------------------

def time_intervals_to_array(
    intervals: np.ndarray | list[tuple[float, float]]
) -> np.ndarray:
    """
    Convert ....
    """

    intervals = np.asarray(intervals)

    if intervals.ndim != 2 or intervals.shape[1] != 2:
        raise ValueError("Intervals must have shape (n_intervals, 2)")

    if len(intervals) == 0:
        raise ValueError("At least one interval must be supplied")

    if np.any(intervals[:, 1] <= intervals[:, 0]):
        raise ValueError("Each interval must satisfy start < end")

    if not np.all(intervals[:-1, 1] == intervals[1:, 0]):
        raise ValueError("Time intervals are not contiguous")

    return intervals

def time_array_to_time_points(intervals):
    return np.concatenate([
        intervals[:1, 0],
        intervals[:, 1]
    ])

        # TODO: what if we mix incidence and prevalence?

        # if map = None: raw output

        # if map:
        #   - no domain
        #       -- point
        #       -- transform
        #   - domain
        #       -- new function

from pygom.inference.error_models import ERROR_MAP

@dataclass
class Observable:
    #TODO: separate into compiled observable?
    """
    Observed data, how it is related to compartmental model output
    and how we assess model vs data agreement
    """
    # User input
    value: float|np.ndarray
    error: str
    value_name: str|None = None
    domain: np.ndarray|None = None
    domain_name: str|None = None
    map: Callable|None = None
    state_id: str|None = None
    event_id: str|None = None

    # Created post init
    error_model: ErrorModel = field(init=False)


    def __post_init__(self):
        self.simulation_times = None
        self.error_model = ERROR_MAP[self.error.lower()]

        if self.map is None:
            if (self.state_id is not None) and (self.event_id is not None):
                raise(ValueError("Cannot declare both a state and an event"))
            if (self.state_id is None) and (self.event_id is None):
                raise(ValueError("Need a state or event if no map has been declared"))

            # Set up state observable
            if self.state_id is not None:
                if self.value_name:
                    raise(ValueError("If state_id has been specified, do not provide value_name as well"))
                self.value_name = self.state_id

                def default_map(sim_out, domain):
                    state_names = sim_out[0].state_ids
                    state_index = state_names.index(self.state_id)
                    return sim_out[0].result.y[:, state_index]

                self.domain_name = "time"
                self.simulation_times = self.domain

            # Set up event count observable
            elif self.event_id is not None:
                if self.value_name:
                    raise(ValueError("If event_id has been specified, do not provide value_name as well"))
                self.value_name = self.event_id

                def default_map(sim_out, domain):                
                    event_names = sim_out[0].event_ids
                    event_index = event_names.index(self.event_id)
                    return sim_out[0].result.event_counts[:, event_index]

                self.domain_name = "time_interval"
                self.domain = time_intervals_to_array(self.domain)
                self.simulation_times = time_array_to_time_points(self.domain)
                
            self.map = default_map

        # Set up transformed data observable
        else:
            if self.value_name is None:
                raise(ValueError("Need to declare value name"))
            # if self.domain is None:
            #     raise(ValueError("Need to declare domain"))
            # if self.domain_name is None:
            #     raise(ValueError("Need to declare domain_name"))
            if (self.state_id is not None) or (self.event_id is not None):
                raise(ValueError("Cannot declare map and state or event ID "))

    def evaluate(self, sim_out):
        """
        Take simulation output and produce observable
        """
        return self.map(sim_out, self.domain)

# ---------------------------------------------------------------------
# Variable classes
# ---------------------------------------------------------------------

## Unknown ##

@dataclass
class UnknownSpec:
    lower: float = -np.inf              # TODO: For now, we have scalar unknowns
    upper: float = np.inf

    # Method specific attributes
    # TODO: Maybe inherit from Unknown to have ABCUnknown, MLEUnknown?
    initial_guess: float | None = None
    prior: Prior | None = None

    def __post_init__(self):

        # TODO: prior must be defined between limits

        # Lower limit must be strictly less than upper limit
        if self.lower >= self.upper:
            raise ValueError(
                f"Lower bound ({self.lower}) "
                f"must be less than upper bound ({self.upper})"
            )

        # Initial guess must fall between limits
        if self.initial_guess is not None:
            if not (self.lower <= self.initial_guess <= self.upper):
                raise ValueError(
                    f"Initial guess ({self.initial_guess}) "
                    f"must be within upper and lower bounds."
                )

        # If uniform prior, automatically set upper and lower limits
        if self.prior is not None:
            if isinstance(self.prior, UniformPrior):
                self.lower = self.prior.lower
                self.upper = self.prior.upper

# ---------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------

@dataclass
class Unknowns:
    parameters: dict[str: UnknownSpec] = field(default_factory=dict)
    initial_conditions: dict[str: UnknownSpec] = field(default_factory=dict)

    def __post_init__(self):
        
        # Check conflicts between lists
        overlap = set(self.param_ids) & set(self.initial_condition_ids)
        if overlap:
            raise ValueError(
                f"Unknown specified as both parameter and initial condition: {sorted(overlap)}"
            )

    @property
    def param_ids(self):
        return self.parameters.keys()

    @property
    def initial_condition_ids(self):
        # return set([id[:-3] for id in self.initial_conditions.keys()])
        return self.initial_conditions.keys()


@dataclass
class Fixed:
    parameters: dict[str, float] = field(default_factory=dict)
    initial_conditions: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        overlap = self.param_ids & self.initial_condition_ids

        if overlap:
            raise ValueError(
                f"Fixed specified as both parameter and initial condition: {sorted(overlap)}"
            )

    @property
    def param_ids(self):
        return self.parameters.keys()

    @property
    def initial_condition_ids(self):
        # return set([id[:-3] for id in self.initial_conditions.keys()])
        return self.initial_conditions.keys()

## Generic container for variables ##

@dataclass
class ModelVariables:
    parameters: dict[str, float] = field(default_factory=dict)
    initial_conditions: dict[str, float] = field(default_factory=dict)

    @property
    def param_ids(self):
        return self.parameters.keys()

    @property
    def initial_condition_ids(self):
        return self.initial_conditions.keys()
    

## Derived (but not estimated) ##

# @dataclass(frozen=True)
# class ResolverVariables:
#     parameters: set[str] = field(default_factory=set)
#     initial_conditions: set[str] = field(default_factory=set)

# class Resolver:
#     inputs = ResolverVariables()
#     outputs = ResolverVariables()

#     def resolve(self, values: ModelVariables) -> ModelVariables:
#         raise NotImplementedError    


class Resolver:
    inputs: set[str] = field(default_factory=set)
    outputs: set[str] = field(default_factory=set)

    def __init__(self):
        self.input_parameters = set()
        self.input_initial_conditions = set()
        
        for input in self.inputs:
            if input.endswith("(0)"):
                input_id = input[:-3]
                self.input_initial_conditions.add(input_id)
            else:
                self.input_parameters.add(input)

        self.output_parameters = set()
        self.output_initial_conditions = set()
        
        for output in self.outputs:
            if output.endswith("(0)"):
                output_id = output[:-3]
                self.output_initial_conditions.add(output_id)
            else:
                self.output_parameters.add(output)

    def resolve(self, values: dict[str: float]) -> dict[str: float]:
        raise NotImplementedError

    def package_out(self, values):

        out = self.resolve(values)

        parameters = dict()
        initial_conditions = dict()
        
        for key, value in out.items():
            if key.endswith("(0)"):
                key = key[:-3]
                initial_conditions[key] = value
            else:
                parameters[key] = value

        return ModelVariables(
            parameters=parameters,
            initial_conditions=initial_conditions
        )



# ---------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------

# TODO: 
# 1) Currently these do not return SimulationResult but take [0].result
# 2) Bit annoying for user to set solver kwargs

class Simulator:
    """
    Evaluate a configured model and return a defined SimulationResult. 
    """
    def __init__(self, times, options):
        self.times = times
        self.options = options

    def simulate(self, model):
        """
        Overloaded by child classes
        """
        raise NotImplementedError

class DeterministicSimulator(Simulator):
    """
    Basic deterministic simulator
    """
    is_stochastic = False

    def simulate(self, model) -> SimulationResult:
        return model.solve_deterministic(self.times, **self.options)

class StochasticSimulator(Simulator):
    """
    Basic stochastic simulator
    """
    is_stochastic = True

    def simulate(self, model) -> SimulationResult:
        return model.solve_stochastic(self.times, **self.options)

# ---------------------------------------------------------------------
# Specify the fitting problem (not the method)
# ---------------------------------------------------------------------

from typing import Any

@dataclass
class FittingProblem:
    """
    Combine the model, simulator, unknowns and targets without running inference.

    Perform some consistency checks
    """
    model: Model
    parameters: dict[str, float | UnknownSpec]
    initial_conditions: dict[str, float | UnknownSpec]
    observables: list[Observable]
    simulation_times: np.ndarray | None = None
    simulation_method: str = "deterministic"
    simulation_options: dict[str, Any] = field(default_factory=dict)
    resolvers: list[Resolver] = field(default_factory=list)

    # post init
    simulator: Simulator = field(init=False)
    unknowns: Unknowns = field(init=False)
    fixed: Fixed = field(init=False)

    def __post_init__(self):

        ## Simulator ##

        # Check consistent simulator times
        times = []
        for observable in self.observables:
            if observable.simulation_times is not None:
                times.append(observable.simulation_times)
        if not all(np.array_equal(times[0], arr) for arr in times[1:]):
            raise ValueError("Different time values given for different observables")

        if len(times)>=1:
            if self.simulation_times is None:
                self.simulation_times = times[0]
            else:
                raise ValueError("Simulation times declared globally and per observable")

        if self.simulation_method=="stochastic":
            self.simulator = StochasticSimulator(self.simulation_times, self.simulation_options)
        elif self.simulation_method=="deterministic":
            self.simulator = DeterministicSimulator(self.simulation_times, self.simulation_options)
        else:
            raise ValueError(f"Invalid simulator method: {self.simulation_method}, must be 'stochastic' or 'deterministic'")


        ## Knowns and unknowns ##

        unknown_parameters = dict()
        fixed_parameters = dict()
        for param_id, value in self.parameters.items():
            if isinstance(value, UnknownSpec):
                unknown_parameters[param_id] = value
            else:
                fixed_parameters[param_id] = value


        unknown_initial_conditions = dict()
        fixed_initial_conditions = dict()
        for initial_conditions_id, value in self.initial_conditions.items():
            if isinstance(value, UnknownSpec):
                unknown_initial_conditions[initial_conditions_id] = value
            else:
                fixed_initial_conditions[initial_conditions_id] = value

        self.unknowns = Unknowns(unknown_parameters, unknown_initial_conditions)
        self.fixed = Fixed(fixed_parameters, fixed_initial_conditions)

        #
        # For the first time, the model and knowns/unknowns are in the
        # same place, so we can perform some consistency checks
        # 

        # Check parameter consistency

        self._check_consistency(
            unknown_vars=set(self.unknowns.param_ids),
            fixed_vars=set(self.fixed.param_ids),
            resolver_vars=set().union( *(r.output_parameters for r in self.resolvers) ),
            model_vars=set(self.model.parameter_ids),
            var_type="Parameter"
        )

        # Check initial condition consistency

        self._check_consistency(
            unknown_vars=set(self.unknowns.initial_condition_ids),
            fixed_vars=set(self.fixed.initial_condition_ids),
            resolver_vars=set().union( *(r.output_initial_conditions for r in self.resolvers) ),
            model_vars=set(self.model.state_ids),
            var_type="State"
        )

    def _check_consistency(
        self,
        unknown_vars: set[str],
        fixed_vars: set[str],
        resolver_vars: set[str],
        model_vars: set[str],
        var_type: str
    ):
        provided = unknown_vars | fixed_vars | resolver_vars

        # Every specified variable must exist in the model
        extra = provided - model_vars
        if extra:
            raise ValueError(f"{var_type}s not found in model: {sorted(extra)}")

        # Every model variable must be accounted for
        missing = model_vars - provided
        if missing:
            raise ValueError(f"Model {var_type}s not accounted for: {sorted(missing)}")
