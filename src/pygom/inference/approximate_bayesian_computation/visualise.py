"""
Functions to visualise output of ABC fit
"""

# TODO: legend placement in plots

import pandas as pd
from scipy.stats import gaussian_kde
import numpy as np
import matplotlib.pyplot as plt

def plot_posterior_evolution(fit, max_gen: int=20, max_var: int=25, force_prior_include=False):
    """
    Plot evolution of posterior distribution per parameter

    Parameters
    ----------
    max_gen : int (default=20)
        Maximum number of generations to include in plot, if exceeded
        plot will show max_gen latest generations
    max_var: int (default=25)
        Maximum number of variables to include in plot
    force_prior_include: bool (default=False)       TODO: implement this bit
        Include prior in the plot, even if not within max_gen of final generation.
    """
    
    unknown_ids = fit.ids
    n_var = len(unknown_ids)

    gens = fit.generations
    n_gen = len(gens)

    # subset data    
    if n_gen > max_gen:
        idx_0 = -max_gen
    else:
        idx_0 = 0
    gens = gens[idx_0:]
    n_gen = len(gens)

    n_plot = min(n_var, max_var)
    if n_var>max_var:
        print(f"Showing first {max_var} of {n_var} variables")
    unknown_ids = unknown_ids[:n_plot]

    dim = np.sqrt(n_var)
    ncol = int(np.ceil(dim))
    nrow = int(np.ceil(n_var / ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize = (2.5 * 1.6 * ncol, 2.5 * nrow))

    if n_var > 1:
        ax = axes.flatten()
    else:
        ax = [axes]

    cols = plt.cm.viridis(np.linspace(0, 1, n_gen))

    for i, id in enumerate(unknown_ids):
        xmin = min(g.population.particles[:, i].min() for g in gens)
        xmax = max(g.population.particles[:, i].max() for g in gens)
        x = np.linspace(xmin, xmax, 500)

        # Make most recent generations more opaque
        alphas = np.linspace(0.2, 1.0, n_gen)
    
        for g in range(len(gens)):
            alpha = alphas[g]

            particles = gens[g].population.particles
            weights = gens[g].population.weights

            kde = gaussian_kde(particles[:, i], weights=weights)

            if gens[g].generation_number==0:
                ax[i].plot(x, kde(x), label="Prior", color="black", linestyle="--")
            else:
                ax[i].plot(x, kde(x), alpha=alpha, label=f"Gen {gens[g].generation_number}", color=cols[g])

        ax[i].set_title(id)

    ## Legend ##
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.02, 0.5))

    ## Unused panels ##
    for j in range(n_var, len(ax)):
        fig.delaxes(ax[j])

    plt.tight_layout()
    plt.show()

def plot_error_evolution(fit, max_gen: int=5, max_observables: int=25):
    """
    Plot evolution of observable errors vs generation

    Parameters
    ----------
    max_gen : int (default=5)
        Maximum nmber of generations to include in plot
    max_observables : int (default=16)
        Maximum nmber of observables to include in plot
    """

    observable_ids = [observable.value_name for observable in fit.fitting_problem.observables]
    n_observables = len(observable_ids)

    gens = fit.generations
    n_gen = len(gens)

    # subset data    
    if n_gen > max_gen:
        idx_0 = -max_gen
    else:
        idx_0 = 0
    gens = gens[idx_0:]
    n_gen = len(gens)

    n_plot = min(n_observables, max_observables)
    if n_observables>max_observables:
        print(f"Showing first {max_observables} of {n_observables} variables")
    observable_ids = observable_ids[:n_plot]

    dim = np.sqrt(n_observables)
    ncol = int(np.ceil(dim))
    nrow = int(np.ceil(n_observables / ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize = (2.5 * 1.6 * ncol, 2.5 * nrow))

    if n_observables > 1:
        ax = axes.flatten()
    else:
        ax = [axes]

    cols = plt.cm.viridis(np.linspace(0, 1, n_gen))

    for i, id in enumerate(observable_ids):
        xmin = min(g.population.errors[:, i].min() for g in gens)
        xmax = max(g.population.errors[:, i].max() for g in gens)
        x = np.linspace(xmin, xmax, 500)

        # Make most recent generations more opaque
        alphas = np.linspace(0.2, 1.0, n_gen)
    
        for g in range(len(gens)):
            alpha = alphas[g]

            errors = gens[g].population.errors
            weights = gens[g].population.weights

            kde = gaussian_kde(errors[:, i], weights=weights)

            if gens[g].generation_number==0:
                ax[i].plot(x, kde(x), label="Prior", color="black", linestyle="--")
            else:
                ax[i].plot(x, kde(x), alpha=alpha, label=f"Gen {gens[g].generation_number}", color=cols[g])

        ax[i].set_xlabel(f"Error {id}")

    ## Legend ##
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.02, 0.5))

    ## Unused panels ##
    for j in range(n_observables, len(ax)):
        fig.delaxes(ax[j])

    plt.suptitle("Absolute error evolution")
    plt.tight_layout()
    plt.show()

def plot_corr(fit, n_var_max: int=10, bins: int=20):
    """
    Pariwise correlation of unknown variables in final generation.

    Parameters
    ----------
    n_var_max : int (default=10)
        Maximum number of variables to include in plot
    bins: int (default=20)
        Number of bins to use for marginal histograms
    """

    # Final generation of particles
    particles = fit.generations[-1].population.particles

    unknown_ids = fit.ids
    n_var = len(unknown_ids)

    if n_var < 2:
        print("Only 1 variable, correlation not applicable")
        return

    n_plot = min(n_var, n_var_max)

    if n_var > n_var_max:
        print(f"Showing first {n_var_max} of {n_var} variables")

    particles = particles[:, :n_plot]

    corr = np.corrcoef(particles.T)
    corr_cmap = plt.cm.RdBu_r

    fig, axes = plt.subplots(n_plot, n_plot, figsize=(2*n_plot, 2*n_plot))

    if n_plot == 2:
        axes = np.array(axes).reshape(2, 2)

    for i in range(n_plot):
        for j in range(n_plot):
            ax = axes[j, i]

            # Diagonal: marginal posterior
            if i == j:
                ax.hist(particles[:, i], bins=bins, color="grey", alpha=0.8)

            # Lower triangle: scatter
            elif j > i:
                ax.scatter(particles[:, i], particles[:, j], s=4, color="grey", alpha=0.4)

            # Upper triangle: correlation coefficient
            else:
                r = corr[j, i]
                ax.text(0.5, 0.5, f"{r:.2f}", ha="center", va="center", fontsize=12, transform=ax.transAxes)
                ax.set_facecolor(corr_cmap((r + 1) / 2))

            # Remove ticks for interior panels
            if j < n_plot - 1:
                ax.set_xticklabels([])
            if i > 0:
                ax.set_yticklabels([])

    # Add axis labels for exterior panels
    for i in range(n_plot):
        axes[-1, i].set_xlabel(unknown_ids[i])
        axes[i, 0].set_ylabel(unknown_ids[i])

    plt.tight_layout()
    plt.show()

def plot_posterior_predictions(fit, n_draw: int=20, max_observables: int=16):
    """
    Plot posterior predictions of each observable against data.

    Parameters
    ----------
    n_draw : int (default=20)
        Number of draws from posterior to use for 2D trajectory plots
    max_observables : int (default=16)
        Maximum nmber of observables to include in plot
    """

    gen = fit.generations[-1]                       # only look at last generation
    predictions = gen.population.predictions

    n_observables = len(fit.fitting_problem.observables)
    n_observables = min(n_observables, max_observables)

    n_pred = len(predictions)
    n_draw = min(n_pred, n_draw)

    dim = np.sqrt(n_observables)
    ncol = int(np.ceil(dim))
    nrow = int(np.ceil(n_observables / ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize = (2.5 * 1.6 * ncol, 2.5 * nrow))

    if n_observables > 1:
        axes_flat = axes.flatten()
    else:
        axes_flat = [axes]

    for observable_idx, ax in enumerate(axes_flat):

        data_values = fit.fitting_problem.observables[observable_idx].value
        data_name = fit.fitting_problem.observables[observable_idx].value_name

        if not isinstance(data_values, (list, np.ndarray)):
            vals = []
            for pred in predictions:
                vals.append(pred[observable_idx])

            ax.hist(vals, color="grey", alpha=0.5, bins=20)
            ax.axvline(data_values, color="black", linestyle="--", label="observable")
            ax.set_xlabel(data_name)
            ax.set_ylabel("count")

        else:

            domain_name = fit.fitting_problem.observables[observable_idx].domain_name
            x = fit.fitting_problem.observables[observable_idx].domain

            if domain_name == "time_interval":
                time_intevals = x
                time_from = time_intevals[:, 0]
                time_to = time_intevals[:, 1]
                width = time_to - time_from
                midpoint = 0.5 * (time_from + time_to)

                for i in range(n_draw):
                    pred = predictions[i]
                    pred = pred[observable_idx]
                    ax.plot(midpoint, pred, color="grey", alpha=0.5)

                ax.bar(x=time_from, height=data_values, width=width, align="edge", edgecolor="black", alpha=0.3, label="observable")
            else:

                for i in range(n_draw):
                    pred = predictions[i]
                    pred = pred[observable_idx]
                    ax.plot(x, pred, color="grey", alpha=0.5)

                ax.plot(x, data_values, color="black", label="observable", marker="o")

            ax.set_xlabel(domain_name)
            ax.set_ylabel(data_name)

        ax.legend()

    plt.suptitle(f"Posterior observable predictions after {gen.generation_number} generations")
    plt.tight_layout()
    plt.show()

def get_ci(fit, ci=95) -> pd.DataFrame:
    """
    Numeric summary of unknown posterior distributions

    TODO: should these be weighted?
    TODO: make this something easily fed back into a pygom model
    """

    if not (0 < ci < 100):
        raise ValueError("Credible Interval, ci, must lie between 0 and 100")

    alpha = 1 - ci/100
    lo = alpha/2
    hi = 1 - alpha/2

    unknown_ids = fit.ids

    particles = fit.generations[-1].population.particles

    rows = []
    for i, id in enumerate(unknown_ids):
        samp = particles[:, i]
        median, qlo, qhi = np.quantile(samp, [0.5, lo, hi])

        rows.append({
            "variable": id,
            "mean": samp.mean(),
            "median": median,
            "std": samp.std(),
            f"{ci:.0f}% CI lower": qlo,
            f"{ci:.0f}% CI upper": qhi,
            "width": qhi - qlo
        })

    return pd.DataFrame(rows)

def plot_diagnostics(fit, max_gen:int = 20):
    """
    ABC diagnostics:
        1. Out of bounds particle proposal rejection rate
        2. Above tolerance particle proposal rejection rate
        3. Tolerance threshold
        4. Effective Sample Size (ESS)
    """

    gens = fit.generations
    n_gen = len(gens)
    n_gen = min(max_gen, n_gen)

    gens = gens[-n_gen:]

    gen_number = [g.generation_number for g in gens]
    oob_rej = [g.rejection_rate_bounds for g in gens]
    tol_rej = [g.rejection_rate_tolerance for g in gens]

    tol = [
        np.nan if np.isinf(g.tolerance) else g.tolerance
        for g in gens
    ]

    ess = [g.ess for g in gens]
    metrics = {
        "Out of bounds rejection rate": oob_rej,
        "Above tolerance rejection rate": tol_rej,
        "Tolerance": tol,
        "ESS": ess
    }

    fig, ax = plt.subplots(2, 2, figsize=(10, 5), sharex=True)
    axes = ax.flatten()

    for i, (var, dat) in enumerate(metrics.items()):
        axes[i].plot(gen_number, dat, marker="o")
        axes[i].set_title(var)
        axes[i].set_ylim(bottom=0)

        if (var=="Out of bounds rejection rate") or (var=="Above tolerance rejection rate"):
            axes[i].set_ylim(0, 1)

        axes[i].set_xticks(gen_number)

    for ax in axes[:2]:
        ax.tick_params(labelbottom=False)

    for ax in axes[2:]:
        ax.set_xlabel("Generation")

    plt.tight_layout()
    plt.show()