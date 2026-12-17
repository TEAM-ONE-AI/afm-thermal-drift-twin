"""Rival drift models, all fitted on the same record and asked the same question.

Every model offers predict(t, setpoint, sensors) -> displacement [time, xyz]. Only the sensor-driven one uses `sensors`.
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.signal import lfilter


@dataclass
class Record:
    """What a real user would have after one heating run. Nothing else reaches the fitting code."""

    t: np.ndarray
    setpoint: np.ndarray
    sensors: np.ndarray  # [time / 10 s, sensor]
    track_t: np.ndarray
    track: np.ndarray  # [observation, xyz]

    def until(self, end_s, sensor_every_s):
        keep = self.t <= end_s
        seen = self.track_t <= end_s
        n = int(end_s // sensor_every_s) + 1
        return Record(self.t[keep], self.setpoint[keep], self.sensors[:n], self.track_t[seen], self.track[seen])


def independent_share(record, points):
    """Weight of each drift point: strips from the same minute do not count as independent evidence.

    One independent point per minute of the run, so the weight is sqrt(minutes / points).
    """
    minutes = (record.t[-1] - record.t[0]) / 60
    return np.sqrt(minutes / points) if points > minutes else 1.0


def low_pass(x, tau, dt):
    keep = np.exp(-dt / tau)
    return lfilter([1 - keep], [1, -keep], x, axis=0)


# ------------------------------------------------------------------ heat-flow models
@dataclass
class HeatModel:
    """A network of bodies; the options switch single ingredients off."""

    capacity: dict
    links: dict
    drift: dict
    mixture: dict  # sensor -> {body: share}
    config: dict
    fit_links: bool = True
    fit_drift: bool = True
    prior_scale: float = 1.0
    sensors_used: tuple = (0, 1, 2, 3)
    perfect_stage: bool = False  # ignore the controller: the stage is exactly at the setpoint
    fit_loss: bool = False  # add a loss that grows with temperature squared
    loss: float = 0.0
    track_error_nm: tuple | None = None  # if given, the tracked drift also helps to find the links (x, y, z)
    use_sensors: bool = True
    flexible: bool = False  # add hidden bodies on every link and weak hidden connections, fitted with a penalty
    extras: tuple = ()  # the fitted extras, in units of their prior widths (see expanded); empty means none

    # ------------------------------------------------------------ the flexible network
    def extra_pairs(self):
        """Pairs of parts (and the room) that have no link: candidates for a weak hidden connection."""
        nodes = [*self.capacity, "ambient"]
        linked = {frozenset(k.split("-")) for k in self.links}
        pairs = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1 :] if frozenset((a, b)) not in linked]
        return [f"{a}-{b}" for a, b in pairs]

    def extra_count(self):
        return 2 * len(self.links) + len(self.extra_pairs()) if self.flexible else 0

    def expanded(self, link_values, extras):
        """Heat capacities [set, body] and links of the network the simulation runs, for several parameter sets.

        Without flexible: the six bodies and nine links. With flexible, each link a-b becomes a - h - b with a hidden
        body h: a-h keeps the link's conductance g, h-b has g / r with r the extra resistance in units of the link's
        own, and h has heat capacity c. Every unlinked pair gets a weak connection of conductance w. The extras are
        given in units of their prior widths; r, c and w are the absolute values times the widths, plus a negligible
        floor, so zero extras give the plain network.
        """
        bodies, names, sets = list(self.capacity), list(self.links), len(link_values)
        C = np.repeat(np.array(list(self.capacity.values()), float)[None], sets, 0)
        if not self.flexible:
            return bodies, C, [(*n.split("-"), link_values[:, j]) for j, n in enumerate(names)]
        f, L = self.config["calibration"]["flexible"], len(names)
        r = f["smallest_resistance"] + np.abs(extras[:, :L]) * f["extra_resistance_prior"]
        c = f["smallest_capacity_J_per_K"] + np.abs(extras[:, L : 2 * L]) * f["hidden_capacity_prior_J_per_K"]
        w = np.abs(extras[:, 2 * L :]) * f["extra_link_prior_W_per_K"]
        hidden = [f"hidden {n}" for n in names]
        C = np.hstack([C, c])
        links = []
        for j, name in enumerate(names):
            a, b = name.split("-")
            links += [(a, hidden[j], link_values[:, j]), (hidden[j], b, link_values[:, j] / r[:, j])]
        links += [(*pair.split("-"), w[:, k]) for k, pair in enumerate(self.extra_pairs())]
        return bodies + hidden, C, links

    def hidden_values(self):
        """The fitted extras in physical units, for the saved twin."""
        if not self.flexible:
            return {}
        f, names = self.config["calibration"]["flexible"], list(self.links)
        z, L = np.asarray(self.extras, float), len(self.links)
        return {
            "extra_resistance_share": {n: float(abs(z[j]) * f["extra_resistance_prior"]) for j, n in enumerate(names)},
            "hidden_capacity_J_per_K": {
                n: float(abs(z[L + j]) * f["hidden_capacity_prior_J_per_K"]) for j, n in enumerate(names)
            },
            "extra_link_W_per_K": {
                n: float(abs(z[2 * L + k]) * f["extra_link_prior_W_per_K"]) for k, n in enumerate(self.extra_pairs())
            },
        }

    def temperatures(self, setpoint, dt, link_values, losses, extras=None):
        """Simulate several parameter sets at once. Returns [set, time, body] for the named bodies only."""
        sets = len(link_values)
        if extras is None:
            extras = np.repeat(np.asarray(self.extras, float).reshape(1, -1), sets, 0)
        if extras.shape[1] < self.extra_count():  # not fitted yet: the extras have no effect
            extras = np.zeros((sets, self.extra_count()))
        bodies, C, links = self.expanded(link_values, extras)
        n, named = len(bodies), len(self.capacity)
        K = np.zeros((sets, n, n))
        for a, b, g in links:
            for here, there in ((a, b), (b, a)):
                if here != "ambient":
                    i = bodies.index(here)
                    K[:, i, i] += g
                    if there != "ambient":
                        K[:, i, bodies.index(there)] -= g
        block = np.zeros((sets, 2 * n, 2 * n))
        block[:, :n, :n] = -K / C[:, :, None]
        block[:, :n, n:] = np.eye(n)[None] / C[:, :, None]
        step = expm(block * dt)
        control, stage = self.config["controller"], bodies.index("stage")
        decay, gain = step[:, :n, :n], step[:, :n, n + stage]
        lowest = -np.inf if self.perfect_stage else 0.0
        highest = np.inf if self.perfect_stage else control["max_power_W"]
        T, integral = np.zeros((sets, len(setpoint), n)), np.zeros(sets)
        now = T[:, 0]
        for k in range(len(setpoint) - 1):
            error = setpoint[k] - now[:, stage]
            wanted = control["proportional_W_per_K"] * error + integral
            power = np.minimum(np.maximum(wanted, lowest), highest)
            integral = integral + np.where(power == wanted, control["integral_W_per_K_s"] * error * dt, 0)
            heat = power - losses * now[:, stage] * np.abs(now[:, stage])
            now = (decay @ now[..., None])[..., 0] + gain * heat[:, None]
            T[:, k + 1] = now
        return T[..., :named]

    def sensor_matrix(self):
        names = self.config["sensors"]["names"]
        mix = np.array([[self.mixture[s].get(b, 0.0) for b in self.capacity] for s in names])
        return mix[list(self.sensors_used)]

    def fitted(self, record):
        model = self._fit_links(record) if self.fit_links else self
        return model._fit_drift(record) if self.fit_drift else model

    def _fit_links(self, record):
        s, cal, dt = self.config["sensors"], self.config["calibration"], record.t[1] - record.t[0]
        start, every = np.array(list(self.links.values())), round(s["sample_every_s"] / dt)
        noise = np.hypot(s["noise_K"], cal["model_error_K"])
        width = cal["conductance_prior"] * self.prior_scale
        count, typical_loss = len(start), 4e-4
        first_extra = count + self.fit_loss  # then the extras of the flexible network, in units of their priors

        def mismatch(many):
            losses = many[:, count] * typical_loss if self.fit_loss else np.full(len(many), self.loss)
            links, extras = start * np.exp(np.clip(many[:, :count], -7, 7)), many[:, first_extra:]
            T = self.temperatures(record.setpoint, dt, links, losses, extras)
            felt = low_pass((T @ self.sensor_matrix().T).transpose(1, 0, 2), s["lag_s"], dt)[::every]
            gap = (felt - record.sensors[:, None, list(self.sensors_used)]) / noise
            parts = [many[:, :first_extra] / width, many[:, first_extra:]]  # the extras: a penalty of width 1
            if self.use_sensors:
                parts.append(gap.transpose(1, 0, 2).reshape(len(many), -1))
            if self.track_error_nm:
                parts.append(np.array([self._track_gap(one, record) for one in T]))
            return np.hstack(parts)

        def jacobian(p):
            h = 1e-3
            out = mismatch(np.vstack([p, p + h * np.eye(len(p))]))
            return (out[1:] - out[0]).T / h

        guess = np.zeros(first_extra + self.extra_count())
        fit = least_squares(lambda p: mismatch(p[None])[0], guess, jac=jacobian, max_nfev=60, xtol=1e-5, ftol=1e-5)
        if fit.status == 0:  # stopped by max_nfev before xtol or ftol was reached
            warnings.warn(f"link fit stopped after {fit.nfev} evaluations without converging", stacklevel=2)
        links = dict(zip(self.links, start * np.exp(np.clip(fit.x[:count], -7, 7))))
        loss = float(fit.x[count] * typical_loss) if self.fit_loss else self.loss
        return replace(self, links=links, loss=loss, extras=tuple(fit.x[first_extra:].tolist()))

    def _track_gap(self, temperatures, record):
        """Misfit to the tracked drift that is left with the best nm/K values for these temperatures."""
        cal, seen = self.config["calibration"], temperatures[np.searchsorted(record.t, record.track_t)]
        gaps, thin = [], independent_share(record, len(seen))
        for axis, error in enumerate(self.track_error_nm):
            book = np.array([d[axis] for d in self.drift.values()])
            width = cal["drift_prior_fraction"] * np.abs(book) + cal["drift_prior_floor_nm_per_K"]
            A = np.vstack([seen * thin / error, np.diag(1 / width)])
            b = np.r_[record.track[:, axis] * thin / error, book / width]
            gaps.append(A @ np.linalg.lstsq(A, b, rcond=None)[0] - b)
        return np.concatenate(gaps)

    def run(self, t, setpoint):
        return self.temperatures(setpoint, t[1] - t[0], np.array([list(self.links.values())]), np.array([self.loss]))[0]

    def _fit_drift(self, record):
        cal, T = self.config["calibration"], self.run(record.t, record.setpoint)
        seen = T[np.searchsorted(record.t, record.track_t)]
        fitted = np.zeros((len(self.capacity), 3))
        # the same error and the same thinning as in _track_gap, so both stages weigh the data alike
        errors = self.track_error_nm or self.config["instrument"]["track_noise_nm"]
        thin = independent_share(record, len(seen)) if self.track_error_nm else 1.0
        for axis, error in enumerate(errors):
            noise = error / thin
            book = np.array([d[axis] for d in self.drift.values()])
            width = cal["drift_prior_fraction"] * np.abs(book) + cal["drift_prior_floor_nm_per_K"]
            width = width * self.prior_scale
            A, b = np.vstack([seen / noise, np.diag(1 / width)]), np.r_[record.track[:, axis] / noise, book / width]
            fitted[:, axis] = np.linalg.lstsq(A, b, rcond=None)[0]
        return replace(self, drift=dict(zip(self.drift, fitted)))

    def predict(self, t, setpoint, sensors=None):
        return self.run(t, setpoint) @ np.array(list(self.drift.values()))


def without_body(model, body):
    """Remove a body and join its neighbours so that steady heat flow between them is unchanged."""
    touching = {k: g for k, g in model.links.items() if body in k.split("-")}
    links = {k: g for k, g in model.links.items() if k not in touching}
    ends = [(next(e for e in k.split("-") if e != body), g) for k, g in touching.items()]
    total = sum(g for _, g in ends)
    for i, (a, ga) in enumerate(ends):
        for b, gb in ends[i + 1 :]:
            a_, b_ = (b, a) if a == "ambient" else (a, b)
            same = next((k for k in links if set(k.split("-")) == {a_, b_}), f"{a_}-{b_}")
            links[same] = links.get(same, 0) + ga * gb / total
    heir = max((e for e in ends if e[0] != "ambient"), key=lambda e: e[1])[0]
    mixture = {}
    for sensor, shares in model.mixture.items():
        shares = dict(shares)
        if body in shares:
            shares[heir] = shares.get(heir, 0) + shares.pop(body)
        mixture[sensor] = shares
    keep = lambda d: {k: v for k, v in d.items() if k != body}
    return replace(model, capacity=keep(model.capacity), drift=keep(model.drift), links=links, mixture=mixture)


def without_link(model, link):
    return replace(model, links={k: g for k, g in model.links.items() if k != link})


def rewired(model, rng):
    """Same bodies, same number of links, random connections: a deliberately wrong diagram."""
    bodies = [*model.capacity, "ambient"]
    order = [bodies[i] for i in rng.permutation(len(bodies))]
    pairs = {frozenset((order[i], order[rng.integers(i)])) for i in range(1, len(order))}  # everything connected
    while len(pairs) < len(model.links):
        pairs.add(frozenset(rng.choice(bodies, 2, replace=False).tolist()))
    strengths = rng.permutation(list(model.links.values()))
    names = ["-".join(sorted(p, key=bodies.index)) for p in pairs]
    return replace(model, links=dict(zip(sorted(names), strengths)))


# ------------------------------------------------------------------ models without heat physics
TIME_SCALES_S = np.geomspace(20, 7200, 8)


class DelayedResponse:
    """Drift is a weighted sum of delayed copies of the input (the setpoint, or the live sensor readings)."""

    def __init__(self, use_sensors=False, curved=False):
        self.use_sensors, self.curved = use_sensors, curved

    def features(self, t, setpoint, sensors):
        dt, source = t[1] - t[0], setpoint[:, None]
        if self.use_sensors:
            every = (len(t) - 1) // (len(sensors) - 1)
            source = np.array([np.interp(t, t[::every], s) for s in sensors.T]).T
        scales = TIME_SCALES_S[::2] if self.use_sensors else TIME_SCALES_S
        return np.hstack([low_pass(source, tau, dt) for tau in scales]) / 40

    def fitted(self, record):
        X = self.features(record.t, record.setpoint, record.sensors)[np.searchsorted(record.t, record.track_t)]
        self.seen = X
        self.weights = []
        for y in record.track.T:
            options = []
            for strength in np.geomspace(1e-8, 1e2, 21):  # smoothing chosen by leave-one-out error
                G = self.kernel(X, X) + strength * np.eye(len(X))
                inverse = np.linalg.inv(G)
                left_out = (inverse @ y) / np.diag(inverse)
                options.append((np.mean(left_out**2), strength, inverse @ y))
            self.weights.append(min(options, key=lambda o: o[0])[2])
        return self

    def kernel(self, A, B):
        if not self.curved:
            return A @ B.T
        apart = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T
        return np.exp(-apart / 2)

    def predict(self, t, setpoint, sensors):
        return self.kernel(self.features(t, setpoint, sensors), self.seen) @ np.array(self.weights).T
