"""What the thermometers read, how far the sample moves, and the hidden stand-in instrument."""

import numpy as np

from .thermal import ThermalNetwork, simulate_temperatures


class DriftModel:
    """A thermal network plus the displacement each warm body causes."""

    def __init__(self, network, drift_nm_per_K, config):
        self.network = network
        self.drift = np.array([drift_nm_per_K[b] for b in network.bodies], float)  # [body, xyz]
        self.config = config

    def run(self, programme):
        dt = self.config["run"]["time_step_s"]
        t = np.arange(0, programme.corner_times_s()[-1] + dt / 2, dt)
        return self.run_setpoint(t, programme.setpoint(t))

    def run_setpoint(self, t, setpoint):
        T, power = simulate_temperatures(self.network, setpoint, self.config["controller"], t[1] - t[0])
        mount = T[:, self.network.bodies.index("tip_mount")]
        return dict(
            t=t,
            setpoint=setpoint,
            temperatures=T,
            power=power,
            displacement_nm=T @ self.drift,
            cantilever_bending_nm=self.config["cantilever"]["bending_nm_per_K"] * mount,
        )

    def true_sensor_temperatures(self, T, dt):
        """What each thermometer feels, after its own response lag. No noise."""
        s = self.config["sensors"]
        mix = np.array([[s["mixture"][n].get(b, 0.0) for b in self.network.bodies] for n in s["names"]])
        felt = T @ mix.T
        lagged = np.zeros_like(felt)
        keep = np.exp(-dt / s["lag_s"])
        for k in range(1, len(felt)):
            lagged[k] = keep * lagged[k - 1] + (1 - keep) * felt[k]
        return lagged

    def read_sensors(self, result, rng):
        """Noisy, rounded readings at the logging interval. Returns times and temperature rises."""
        s, t = self.config["sensors"], result["t"]
        every = round(s["sample_every_s"] / (t[1] - t[0]))
        clean = self.true_sensor_temperatures(result["temperatures"], t[1] - t[0])[::every]
        noisy = clean + rng.normal(0, s["noise_K"], clean.shape)
        return t[::every], np.round(noisy / s["resolution_K"]) * s["resolution_K"]


def textbook_twin(config):
    tw = config["twin"]
    return DriftModel(
        ThermalNetwork(dict(tw["heat_capacity_J_per_K"]), dict(tw["conductance_W_per_K"])), tw["drift_nm_per_K"], config
    )


def hidden_instrument(config, rng):
    """The stand-in for a real microscope. The fitting code only ever sees its readings."""
    tw, ins = config["twin"], config["instrument"]
    spread, extra = ins["parameter_spread"], ins["extra_body"]
    scatter = lambda values, width: {k: v * rng.lognormal(0, width) for k, v in values.items()}
    capacity = scatter(tw["heat_capacity_J_per_K"], spread["heat_capacity"])
    links = scatter(tw["conductance_W_per_K"], spread["conductance"])
    drift = {b: np.array(v) * rng.normal(1, spread["drift"], 3) for b, v in tw["drift_nm_per_K"].items()}
    capacity["clamp"] = extra["heat_capacity_J_per_K"]
    links |= {k: extra[k] for k in ("holder-clamp", "clamp-frame")}
    drift["clamp"] = extra["drift_nm_per_K"]
    return DriftModel(ThermalNetwork(capacity, links, ins["quadratic_loss_W_per_K2"]), drift, config)


def track_feature(instrument, result, rng):
    """Positions of one stable surface feature, measured now and then, relative to the start."""
    ins, t = instrument.config["instrument"], result["t"]
    every = round(ins["track_every_s"] / (t[1] - t[0]))
    clean = result["displacement_nm"][::every]
    return t[::every], clean + rng.normal(0, ins["track_noise_nm"], clean.shape)
