import numpy as np
from scipy.stats import multivariate_normal
import time
# import logging
from joblib import Parallel, delayed
import os
from .factory import build_covariance, build_aggregator
from .data_classes import Population, Generation

# from .particle_distance import MahalanobisDistance
# from .target_aggregator import EuclideanAggregator, ScaledEuclideanAggregator, MahalanobisAggregator

# TODO:
# 1) Logging instead of printing progress
# 2) Parallel ABC (current joblib implementaion is a bit of an experiment).
#    Probably worth building general parallel backend to be used across pygom
# 3) Sample parameters in transformed space (e.g. log transform)
# 4) Sampling kernel: now only "gaussian". Could add other distributions e.g. "student_t"?
# 5) Tolerance method: now only "quantile". Could add pre-set "fixed" tolerances, "ESS based" tolerances?
# 6) Plot simulation vs data (simple for some objective functions)
# 7) store breakdown of each contribution to tolerance?
# 8) threshold schedule option
# 9) sometimes get "LinAlgError: When `allow_singular is False`, the input matrix must be symmetric positive definite." in _compute_weight()

class ABC:
    """
    Implementation of Approximate Bayesian Computation (ABC) algorithm
    [citation]
    """
    def __init__(
        self,

        # sampling options
        n_particles,
        quantile=0.5,
        initial_tolerance=np.inf,
        max_attempts=1_000_000,

        # distance aggregation
        aggregator_method="euclidean",          # mahalanobis, euclidean, scaled
        target_scales=None,
        aggregator_regularisation=None,

        # covariance options
        covariance_method="global",             # global, local, knn
        # nearest neighbour options
        distance_method="mahalanobis",          # mahalanobis, euclidean, scaled
        k=None,
        parameter_scales=None,
        covariance_regularisation=None,
        distance_regularisation=None,

        # random number generator
        rng=None,

        # parallelisation
        n_workers=None,
        batch_size=32                           # TODO: Maybe scope to optimise batch size
    ):
        self.n_particles = n_particles
        self.quantile = quantile
        self.initial_tolerance = initial_tolerance
        self.max_attempts = max_attempts

        self._objective_aggregator = build_aggregator(
            aggregator_method=aggregator_method,
            scales=target_scales,
            regularisation=aggregator_regularisation
        )

        self.covariance_method = build_covariance(
            covariance_method=covariance_method,
            k=k,
            distance_method=distance_method,
            lengthscales=parameter_scales,
            covariance_regularisation=covariance_regularisation,
            distance_regularisation=distance_regularisation
        )

        self.rng = rng or np.random.default_rng()

        if n_workers is None:
            n_workers = os.cpu_count()
        self.n_workers = n_workers
        self.batch_size = batch_size

    def _sample_prior_taget_error(self, objective, unknowns):
        """
        Estimate relevant scales of target error by randomly sampling from parameter prior.

        This is necessary when, for example, using Mahalanobis-style aggregator to provide
        initial values of target error scales. Other methods which do not require
        calibration will skip this function.
        """

        target_errors = []
        attempts = 0

        while len(target_errors) < self.n_particles:
            # prepare batch of proposals
            proposals = []
            while (len(proposals) < self.batch_size) and (attempts < self.max_attempts):

                attempts += 1

                # propose particle from prior
                theta = np.array([
                    unknown.prior.sample(self.rng)
                    for unknown in unknowns
                ])

                # Check proposal is within allowed range
                if not self._check_within_bounds(unknowns, theta):
                    continue

                proposals.append(theta)

            if attempts > self.max_attempts:
                raise RuntimeError(
                    f"Failed to generate enough accepted particles after {self.max_attempts} attempts"
                )

            # Calculate errors in parallel
            results = Parallel(n_jobs=self.n_workers, backend="loky")(
                delayed(objective)(theta)
                for theta in proposals
            )

            # Accept all particles
            for result in results:
                target_errors.append(result.target_errors)

                if len(target_errors) >= self.n_particles:
                    break

        target_errors = np.array(target_errors)

        return target_errors

    def _initial_generation(self, objective, unknowns):
        """
        Produce the first generation of particles from the prior distributions
        """

        if self._objective_aggregator.requires_calibration:
            errors = self._sample_prior_taget_error(objective, unknowns)
            self._objective_aggregator.prepare(errors)

        tolerance = self.initial_tolerance

        # initialise containers for outputs
        particles = []
        distances = []
        target_errors = []
        predictions = []

        # initialise counters
        attempts = 0
        out_of_bounds_rejections = 0
        above_tolerance_rejections = 0

        while len(particles) < self.n_particles:

            # prepare batch of proposals
            proposals = []
            while (len(proposals) < self.batch_size) and (attempts < self.max_attempts):

                attempts += 1

                # propose particle from prior
                theta = np.array([
                    unknown.prior.sample(self.rng)
                    for unknown in unknowns
                ])

                # Check proposal is within allowed range
                if not self._check_within_bounds(unknowns, theta):
                    out_of_bounds_rejections += 1
                    continue

                proposals.append(theta)

            if attempts > self.max_attempts:
                raise RuntimeError(
                    f"Failed to generate enough accepted particles after {self.max_attempts} attempts"
                )

            # Calculate distances in parallel
            results = Parallel(n_jobs=self.n_workers, backend="loky")(
                delayed(objective)(theta)
                for theta in proposals
            )

            # Process batch by rejecting proposals above tolerance threshold
            for theta, result in zip(proposals, results):

                target_error = result.target_errors
                target_prediction = result.target_predictions

                distance = self._objective_aggregator.evaluate(np.asarray(target_error))

                if distance > tolerance:
                    above_tolerance_rejections += 1
                    continue

                particles.append(theta)
                distances.append(distance)
                target_errors.append(target_error)
                predictions.append(target_prediction)

                if len(particles) >= self.n_particles:
                    break

        particles = np.asarray(particles)
        distances = np.asarray(distances)
        target_errors = np.array(target_errors)
        weights = np.ones(self.n_particles) / self.n_particles      # equal weights
        ess = 1 / sum(weights**2)

        population = Population(
            particles=particles,
            distances=distances,
            errors = target_errors,
            predictions=predictions,
            weights=weights
        )

        # Prepare aggregator for the next generation
        self._objective_aggregator.prepare(target_errors)

        # Calculate rejection rates:
        ## Out of bounds
        rejection_rate_bounds = out_of_bounds_rejections / attempts
        ## Above tolerance
        tolerance_attempts = attempts - out_of_bounds_rejections        # (subset to those which got past the out of bounds checks)
        rejection_rate_tolerance = above_tolerance_rejections / tolerance_attempts

        return Generation(
            population=population,
            generation_number=0,
            out_of_bounds_rejections=out_of_bounds_rejections,
            rejection_rate_bounds=rejection_rate_bounds,
            above_tolerance_rejections=above_tolerance_rejections,
            rejection_rate_tolerance=rejection_rate_tolerance,
            attempts=attempts,
            tolerance=tolerance,
            ess=ess
        )

    def _compute_tolerance(self, distances):
        """
        Calculate tolerance via quantile of particle distance distribution
        """
        return np.quantile(distances, self.quantile)

    def _compute_weight(self, theta, population:Population, unknowns, sigma):
        """
        Compute weight of a particle, theta
        """

        prior_density = np.prod([
            unknown.prior.pdf(value)
            for unknown, value in zip(unknowns, theta)
        ])

        kernel_density = 0.0

        # print(sigma)

        for particle, weight in zip(population.particles, population.weights):
            kernel_density += weight * multivariate_normal.pdf(theta, mean=particle, cov=sigma)

        return prior_density / kernel_density

    def _propose_particle(self, population:Population):
        """
        Propose new particle:
            1) Pick starting point via random weighted sample of previous population
            2) Add random noise according to multivariate normal
        """

        idx = self.rng.choice(self.n_particles, p=population.weights)

        centre = population.particles[idx]
        sigma = self.covariance_method.get_sigma(idx)

        theta = self.rng.multivariate_normal(centre, sigma)

        # return new particle and ancestor index
        return theta, idx

    def _check_within_bounds(self, unknowns, theta):
        """
        Check that particle coordinates do not fall outside of allowed range
        imposed either by limits or prior distribution
        """
        for u, value in zip(unknowns, theta):
            if (
                (value <= u.lower) or
                (value >= u.upper) or
                (u.prior.pdf(value) == 0)
                ):
                return False
        
        return True

    def _next_generation(self, current_generation:Generation, objective, unknowns):
        """
        Move the particles forward one step from current_generation to the next.
        This applies to generations > 0.
        """

        current_population = current_generation.population
        new_genertation_number = current_generation.generation_number + 1
        tolerance = self._compute_tolerance(current_population.distances)

        # Precompute sigma values
        self.covariance_method.prepare(current_population, tolerance)

        # output containers
        new_particles = []
        new_weights = []
        new_distances = []
        new_errors = []
        new_predictions = []

        # diagnostic counters
        attempts = 0
        out_of_bounds_rejections = 0
        above_tolerance_rejections = 0

        while len(new_particles) < self.n_particles:
            # prepare batch of proposals
            proposals = []
            ancestor_indices = []
            while (len(proposals) < self.batch_size) and (attempts < self.max_attempts):

                attempts += 1

                theta, ancestor_idx = self._propose_particle(current_population)

                if not self._check_within_bounds(unknowns, theta):
                    out_of_bounds_rejections += 1
                    continue

                proposals.append(theta)
                ancestor_indices.append(ancestor_idx)

            if attempts > self.max_attempts:
                raise RuntimeError(
                    f"Failed to generate enough accepted particles after {self.max_attempts} attempts"
                )

            # Calculate distances in parallel
            results = Parallel(n_jobs=self.n_workers, backend="loky")(
                delayed(objective)(theta)
                for theta in proposals
            )

            # Process the distances batch

            for (theta, ancestor_idx, result) in zip(proposals, ancestor_indices, results):

                target_errors = result.target_errors
                target_predictions = result.target_predictions

                distance = self._objective_aggregator.evaluate(np.asarray(target_errors))        
                
                if distance > tolerance:
                    above_tolerance_rejections += 1
                    continue

                sigma = self.covariance_method.get_sigma(ancestor_idx)

                weight = self._compute_weight(theta, current_population, unknowns, sigma)

                new_particles.append(theta)
                new_weights.append(weight)
                new_distances.append(distance)
                new_errors.append(target_errors)
                new_predictions.append(target_predictions)

                if len(new_particles) >= self.n_particles:
                    break 

        new_distances = np.asarray(new_distances)
        new_errors = np.asarray(new_errors)
        new_weights = np.asarray(new_weights)
        new_weights /= new_weights.sum()
        ess = 1 / sum(new_weights**2)

        population = Population(
            particles=np.asarray(new_particles),
            distances=new_distances,
            errors=new_errors,
            weights=new_weights,
            predictions=new_predictions
        )

        # Prepare aggregator for the next generation
        self._objective_aggregator.prepare(new_errors)

        # Calculate rejection rates:
        ## Out of bounds
        rejection_rate_bounds = out_of_bounds_rejections / attempts
        ## Above tolerance
        tolerance_attempts = attempts - out_of_bounds_rejections        # (subset to those which got past the out of bounds checks)
        rejection_rate_tolerance = above_tolerance_rejections / tolerance_attempts

        return Generation(
            population=population,
            generation_number=new_genertation_number,
            out_of_bounds_rejections=out_of_bounds_rejections,
            rejection_rate_bounds=rejection_rate_bounds,
            above_tolerance_rejections=above_tolerance_rejections,
            rejection_rate_tolerance=rejection_rate_tolerance,
            attempts=attempts,
            tolerance=tolerance,
            ess=ess
        )

    def _progress_statement(self, generation:Generation, time_taken):
        """
        Summary update to be (optionally) printed after successful generation
        """

        generation_number = generation.generation_number
        out_of_bounds_rejections = generation.out_of_bounds_rejections
        rejection_rate_bounds = generation.rejection_rate_bounds
        above_tolerance_rejections = generation.above_tolerance_rejections
        rejection_rate_tolerance = generation.rejection_rate_tolerance
        attempts = generation.attempts
        tolerance = generation.tolerance
        ess = generation.ess

        # Total
        total_rejections = out_of_bounds_rejections + above_tolerance_rejections
        acceptance_rate_total = (attempts - total_rejections) / attempts

        # Above tolerance
        tolerance_attempts = attempts - out_of_bounds_rejections        # (subset to those which got past the out of bounds checks)

        return (
            f"Generation: {generation_number}\n"
            f"Tolerance: {tolerance:.2f}\n"
            f"Accepted: {(attempts - total_rejections)} / {attempts} ({100*acceptance_rate_total:.1f}%)\n"
            f"Rejected (outside allowed limits): {out_of_bounds_rejections} / {attempts} ({100*rejection_rate_bounds:.1f}%)\n"
            f"Rejected (above distance tolerance): {above_tolerance_rejections} / {tolerance_attempts} ({100*rejection_rate_tolerance:.1f}%)\n"
            f"ESS: {ess:.1f} / {self.n_particles}\n"
            f"Time taken: {time_taken:.2f} seconds\n\n"
        )

    def refine_posterior(self, objective, unknowns, n_generations, previous_generations=None, progress=True):
        """
        Refine posterior distribution by progressing through n_generations.
        This executes the ABC algorithm.
        """

        self.covariance_method.configure(unknowns)

        if previous_generations is not None:        # Resume from previous run
            # logging.info(f"Continuing ABC from generation {previous_generations[-1].generation_number}")
            print(f"Continuing ABC from generation {previous_generations[-1].generation_number}")
            n_generations += 1
            generation = previous_generations[-1]
            out = previous_generations
        else:                                       # Or start from scratch
            t1 = time.time()
            generation = self._initial_generation(objective, unknowns)
            t2 = time.time()
            out = [generation]
        
            if progress:
                # logging.info(self._progress_statement(generation, t2-t1))
                print(self._progress_statement(generation, t2-t1))

        for gen in range(n_generations - 1):
            t1 = time.time()
            generation = self._next_generation(generation, objective, unknowns)
            t2 = time.time()
            out.append(generation)

            if progress:
                # logging.info(self._progress_statement(generation, t2-t1))
                print(self._progress_statement(generation, t2-t1))

        return out