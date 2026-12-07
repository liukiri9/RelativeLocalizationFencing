"""Wang et al., IEEE TIE 73(4), 6335–6345, doi:10.1109/TIE.2025.3637329.

Section III-A, Eqs. (9)–(12), gradient estimator using relative velocity
and range. With zero initial virtual bearing, x = d*xi integrates relative
velocity and Phi = (d0/d)*I, as stated on p. 6339. These identities implement
the bearing kinematics directly. Coordinates are reset on each link admission.
The common fencing controller replaces the paper's prescribed formation task.
"""
import numpy as np


# Section IV-A, numerical formation examples.
FILTER_RATE = 8.0
GRADIENT_GAIN = 10.0


def localization_rhs(state, ranges, initial_ranges, relative_velocity):
    """Return the edge-state derivative and reconstructed relative positions.

    The common edge buffer holds LPF(v*d0/d), LPF(d-d0), LPF(v'xi),
    x, a constant identity block, unused slots, and d0*theta_hat.
    For a scalar d, LPF(d_dot) = alpha*((d-d0)-LPF(d-d0)), including the
    initial-condition correction. This realizes Eq. (11) on sampled ranges
    without taking noisy finite differences.
    """
    omega = state[:, :2]
    range_change = ranges - initial_ranges
    displacement = state[:, 4:6]
    initial_displacement_estimate = state[:, 16:18]
    bearing_parameter = initial_displacement_estimate / initial_ranges[:, None]
    virtual_bearing = displacement / ranges[:, None]
    measured_regressor = relative_velocity * (initial_ranges / ranges)[:, None]
    filtered_range_rate = FILTER_RATE * (range_change - state[:, 2])
    output = filtered_range_rate - state[:, 3]
    residual = output - np.einsum("mi,mi->m", omega, bearing_parameter)
    derivative = np.zeros_like(state)
    derivative[:, :2] = FILTER_RATE * (measured_regressor - omega)
    derivative[:, 2] = filtered_range_rate
    derivative[:, 3] = FILTER_RATE * (np.einsum("mi,mi->m", relative_velocity, virtual_bearing) - state[:, 3])
    derivative[:, 4:6] = relative_velocity
    derivative[:, 16:18] = (initial_ranges * GRADIENT_GAIN * residual)[:, None] * omega
    return derivative, displacement + initial_displacement_estimate
