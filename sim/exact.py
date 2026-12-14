"""Exact base solver for references: L-BFGS preconditioned by the Gauss-Newton diagonal, with an Armijo
backtracking line search, run to convergence on the same energy. torch.optim.LBFGS cannot be used here: its first
trial step 1/|g|_1 is ~100x too long on this stiff energy and its strong-Wolfe zoom (>=10% shrink per try, 25
tries) gives up and returns a zero step, so it silently never moves the particles."""
import torch

from fluid import build_pairs, gauss_newton_diagonal, pair_weights

PAIR_MARGIN = 3.0   # extra pair radius in spacings; the list is valid until any particle drifts margin/2


def exact_solve(episode, max_iterations=1000, history_size=40, relative_tolerance=1e-7):
    """Minimize the step energy from episode.candidate; returns (energies, x). Iterates until the energy stops
    decreasing (relative change below the tolerance for 3 iterations) or max_iterations."""
    x = episode.candidate.detach().clone()
    spacing = episode.params.spacing
    episode.pairs = build_pairs(x, episode.params.h + PAIR_MARGIN * spacing)
    episode.pair_weight = pair_weights(episode.x, episode.pairs, episode.params.h)
    anchor = x.clone()
    inverse_diagonal = 1.0 / gauss_newton_diagonal(x, episode.step_data(), episode.node_fields()).clamp_min(1e-12)
    energy, grad = episode.energy_and_gradient(x)
    history, energies, quiet = [], [float(energy)], 0
    for _ in range(max_iterations):
        q, alphas = grad.clone(), []
        for s, y, rho in reversed(history):
            a = rho * (s * q).sum()
            alphas.append(a)
            q -= a * y
        r = inverse_diagonal * q
        for (s, y, rho), a in zip(history, reversed(alphas)):
            r += s * (a - rho * (y * r).sum())
        direction = -r
        slope = float((grad * direction).sum())
        if slope >= 0:                                    # not a descent direction: restart from the preconditioner
            history.clear()
            direction = -inverse_diagonal * grad
            slope = float((grad * direction).sum())
        t = 1.0
        for _ in range(40):
            new_energy = episode.energy(x + t * direction).detach()
            if float(new_energy) <= float(energy) + 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            break                                         # no decrease possible at float32 precision
        step = t * direction
        x = x + step
        if float((x - anchor).norm(dim=1).max()) > 0.45 * PAIR_MARGIN * spacing:   # keep the pair list complete
            episode.pairs = build_pairs(x, episode.params.h + PAIR_MARGIN * spacing)
            episode.pair_weight = pair_weights(episode.x, episode.pairs, episode.params.h)
            anchor = x.clone()
            history.clear()
            inverse_diagonal = 1.0 / gauss_newton_diagonal(x, episode.step_data(), episode.node_fields()).clamp_min(1e-12)
            energy, grad = episode.energy_and_gradient(x)
            energies.append(float(energy))
            quiet = 0
            continue
        new_energy, new_grad = episode.energy_and_gradient(x)
        y = new_grad - grad
        sy = float((step * y).sum())
        if sy > 1e-12:
            history.append((step, y, 1.0 / sy))
            history = history[-history_size:]
        change = (float(energy) - float(new_energy)) / max(abs(float(energy)), 1e-12)
        energy, grad = new_energy, new_grad
        energies.append(float(energy))
        quiet = quiet + 1 if change < relative_tolerance else 0
        if quiet >= 3:
            break
    return energies, x
