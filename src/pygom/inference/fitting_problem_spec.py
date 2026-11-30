# TODO:
# 1) observation-to-simulation time alignment (time is special in ODEs, so should be simple)
# 2) Allow for calculating some parameters / ICs pre simulation "derived knowns"
# 3) Support for splines?

# TODO: event names
# TODO: MLE
# TODO: functionality to compare models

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

@dataclass
class Observable:
    value: float|np.ndarray
    value_name: str|None = None
    domain: np.ndarray|None = None
    domain_name: str|None = None
    map: Callable|None = None
    state_id: str|None = None
    event_id: str|None = None
    is_stochastic: bool = False
    simulation_times: np.ndarray|None = None

    def __post_init__(self):
        if self.map is None:
            if (self.state_id is not None) and (self.event_id is not None):
                raise(ValueError("Cannot declare both a state and an event"))
            if (self.state_id is None) and (self.event_id is None):
                raise(ValueError("Need at least one of state and event"))
            
            if self.state_id is not None:
                self.out_type = "state"
                self.value_name = self.state_id

                def default_map(sim_out, domain):
                    state_names = sim_out[0].state_ids
                    state_index = state_names.index(self.state_id)
                    return sim_out[0].result.y[:, state_index]

                self.domain_name = "time"
                self.simulation_times = self.domain

            else:
                self.out_type = "event_counts"
                self.value_name = self.event_id

                def default_map(sim_out, domain):                
                    event_names = sim_out[0].event_ids
                    event_index = event_names.index(self.event_id)
                    return sim_out[0].result.event_counts[:, event_index]

                self.domain_name = "time_interval"
                self.domain = time_intervals_to_array(self.domain)
                self.simulation_times = time_array_to_time_points(self.domain)
                
            self.map = default_map
            
        else:
            if self.value_name is None:
                raise(ValueError("Need to declare value name"))
            self.simulation_times = self.domain

    def evaluate(self, sim_out):
        return self.map(sim_out, self.domain)

    def plot(self):
        if self.domain is not None:
            if self.domain_name == "time_interval":
                time_intevals = self.domain

                time_from = time_intevals[:, 0]
                time_to = time_intevals[:, 1]

                width = time_to - time_from
                plt.bar(x=time_from, height=self.value, width=width, align="edge", edgecolor="black")
                plt.xlabel(self.domain_name)
                plt.ylabel(self.value_name)
                plt.show()

            else:
                plt.plot(self.domain, self.value, marker='o')
                plt.xlabel(self.domain_name)
                plt.ylabel(self.value_name)
                plt.show()
        else:
            print(f"{self.value_name}: {self.value}")


@dataclass
class Target:
    """
    - Target value of observation
    - How to evaluate observation from simulation output
    - Error model and weight when combined in grand loss funtion
    - TODO: times?
    """
    observable: Observable
    error_model: ErrorModel
    # weight: float = 1.0           NOTE: this indicates the relative "importance" of a target

from pygom.inference.error_models import ERROR_MAP

def build_target(
    value,
    error_model,
    value_name = None,
    domain = None,
    domain_name = None,
    map = None,
    state_id = None,
    event_id = None,
    is_stochastic = False,
    simulation_times = None
    ):

    observable = Observable(
        value=value,
        value_name=value_name,
        domain=domain,
        domain_name=domain_name,    
        map=map,
        state_id=state_id,
        event_id=event_id,
        is_stochastic=is_stochastic,
        simulation_times=simulation_times
    )

    return Target(
        observable=observable,
        error_model=ERROR_MAP[error_model.lower()]
    )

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
        return self.initial_conditions.keys()


@dataclass
class Fixed():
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

@dataclass(frozen=True)
class ResolverVariables:
    parameters: set[str] = field(default_factory=set)
    initial_conditions: set[str] = field(default_factory=set)

class Resolver:
    inputs = ResolverVariables()
    outputs = ResolverVariables()

    def resolve(self, values: ModelVariables) -> ModelVariables:
        raise NotImplementedError    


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
    def simulate(self, model):
        """
        Overloaded by child classes
        """
        raise NotImplementedError

class DeterministicSimulator(Simulator):
    def __init__(self, times):
        self.is_stochastic = False
        self.times = times

    def simulate(self, model) -> SimulationResult:
        return model.solve_deterministic(self.times, method="RK45")

class StochasticSimulator(Simulator):
    """
    A non working example of what we might want from a stochastic simulator
    where we discard those that go extinct 
    """
    def __init__(self, times, dt, seed=123):
        self.is_stochastic = True
        self.times = times
        self.dt = dt
        self.seed = seed

    def simulate(self, model) -> SimulationResult:

        out = model.solve_stochastic(
            t=self.times,
            method="fixed_tau",
            tau=self.dt,
            iteration=1,
            seed=self.seed,
            checker = "forbidden_state"
        )

        return out

# ---------------------------------------------------------------------
# Specify the fitting problem (not the method)
# ---------------------------------------------------------------------

@dataclass
class FittingProblem:
    """
    Combine the model, simulator, unknowns and targets without running inference.

    Perform some consistency checks
    """
    model: Model
    simulator: Simulator
    unknowns: Unknowns
    fixed: Fixed
    targets: list[Target]
    resolvers: list[Resolver] = field(default_factory=list)

    def __post_init__(self):

        # Check parameter consistency

        self._check_consistency(
            unknown_vars=set(self.unknowns.param_ids),
            fixed_vars=set(self.fixed.parameters),
            resolver_vars=set().union( *(r.outputs.parameters for r in self.resolvers) ),
            model_vars=set(self.model.parameter_ids),
            var_type="Parameter"
        )

        # Check initial condition consistency

        self._check_consistency(
            unknown_vars=set(self.unknowns.initial_condition_ids),
            fixed_vars=set(self.fixed.initial_conditions),
            resolver_vars=set().union( *(r.outputs.initial_conditions for r in self.resolvers) ),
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

def build_fitting_problem(
        model,
        unknowns,
        fixed,
        targets,
        resolvers=[],
        simulator_args=None
):

    for target in targets:
        simulation_times = target.observable.simulation_times
        is_stochastic_simulator = target.observable.is_stochastic
        # TODO: do something if diagreement

    if is_stochastic_simulator:
        simulator = StochasticSimulator(simulation_times, dt=0.1, seed=123)         # TODO: fix the args here
    else:
        simulator = DeterministicSimulator(simulation_times)

    # pack up unknonws and 

    unknown_parameters = dict()
    unknown_initial_conditions = dict()
    
    for unknown_id, unknown_spec in unknowns.items():
        if unknown_id.endswith("(0)"):
            unknown_id = unknown_id[:-3]
            unknown_initial_conditions[unknown_id] = unknown_spec
        else:
            unknown_parameters[unknown_id] = unknown_spec

    unknowns = Unknowns(unknown_parameters, unknown_initial_conditions)

    fixed_parameters = dict()
    fixed_initial_conditions = dict()
    
    for fixed_id, fixed_value in fixed.items():
        if fixed_id.endswith("(0)"):
            fixed_id = fixed_id[:-3]
            fixed_initial_conditions[fixed_id] = fixed_value
        else:
            fixed_parameters[fixed_id] = fixed_value

    fixed = Fixed(fixed_parameters, fixed_initial_conditions)


    fitter = FittingProblem(
        model=model,
        simulator=simulator,
        unknowns=unknowns,
        fixed=fixed,
        resolvers=resolvers,
        targets=targets
    )

    return fitter
