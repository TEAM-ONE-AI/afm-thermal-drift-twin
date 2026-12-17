"""Heat flow: a heating programme goes in, the temperature of every body comes out."""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm


@dataclass
class HeatingProgramme:
    """Heat, hold, cool, rest. Temperatures are rises above ambient."""

    rise_K: float
    heating_rate_K_per_min: float
    hold_min: float
    cooling_rate_K_per_min: float
    rest_min: float

    def corner_times_s(self):
        heated = 60 * self.rise_K / self.heating_rate_K_per_min
        held = heated + 60 * self.hold_min
        cooled = held + 60 * self.rise_K / self.cooling_rate_K_per_min
        return np.array([0.0, heated, held, cooled, cooled + 60 * self.rest_min])

    def setpoint(self, t_s):
        return np.interp(t_s, self.corner_times_s(), [0, self.rise_K, self.rise_K, 0, 0])


@dataclass
class ThermalNetwork:
    """Bodies that store heat, joined by links that conduct it. 'ambient' is fixed at zero rise."""

    heat_capacity: dict
    conductance: dict  # {"stage-sample": W/K, ...}
    quadratic_loss: float = 0.0  # extra loss from the stage, W/K^2
    bodies: list = field(init=False)

    def __post_init__(self):
        self.bodies = list(self.heat_capacity)

    def exchange_matrix(self):
        """K such that the heat leaving each body is K @ temperature."""
        K = np.zeros((len(self.bodies),) * 2)
        for link, g in self.conductance.items():
            a, b = link.split("-")
            for here, there in ((a, b), (b, a)):
                if here != "ambient":
                    i = self.bodies.index(here)
                    K[i, i] += g
                    if there != "ambient":
                        K[i, self.bodies.index(there)] -= g
        return K

    def exact_step(self, dt):
        """Temperature update over dt for constant heat input: T' = decay @ T + gain @ heat."""
        C = np.array([self.heat_capacity[b] for b in self.bodies])
        n = len(C)
        block = np.zeros((2 * n, 2 * n))
        block[:n, :n] = -self.exchange_matrix() / C[:, None]
        block[:n, n:] = np.diag(1 / C)
        step = expm(block * dt)
        return step[:n, :n], step[:n, n:]


def simulate_temperatures(network, setpoint, controller, dt):
    """Follow a stage setpoint (one value per time step). Returns temperatures [time, body] and heater power."""
    decay, gain = network.exact_step(dt)
    stage = network.bodies.index("stage")
    T = np.zeros((len(setpoint), len(network.bodies)))
    power = np.zeros(len(setpoint))
    integral = 0.0
    for k in range(len(setpoint) - 1):
        error = setpoint[k] - T[k, stage]
        wanted = controller["proportional_W_per_K"] * error + integral
        power[k] = np.clip(wanted, 0, controller["max_power_W"])
        if power[k] == wanted:  # stop integrating while the heater is at a limit
            integral += controller["integral_W_per_K_s"] * error * dt
        heat = np.zeros(len(network.bodies))
        heat[stage] = power[k] - network.quadratic_loss * T[k, stage] * abs(T[k, stage])
        T[k + 1] = decay @ T[k] + gain @ heat
    return T, power
