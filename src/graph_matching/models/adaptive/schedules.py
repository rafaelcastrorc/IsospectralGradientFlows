import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .dynamics import UNITS, Steps
from .runtime import state as read_state

# Number of instance features `instance_features` returns.
FEATURES = 7
# Settings each step has in a learned schedule: log bandwidth, mix logit, log temperature.
_SETTINGS = 3
# Clamp for a mix probability before its logit, so the logit of 0 or 1 is finite.
_MIX_EPSILON = 1e-3
# Largest per-pair correction of a conditional schedule, in log units for the bandwidth and
# temperature and in logit units for the mix: a pair's bandwidth and temperature stay
# within a factor e^3 (about 20) of the shared values. The best constant bandwidths of the
# diagnostic grid span about a factor 16 across sizes and corruption levels, so the bound
# leaves room for that adaptation. Without it the network's output is unbounded, and
# because Adam moves every weight by about the learning rate per update, the output moves
# by about the fan-in times that: in the first launch it pushed temperatures to 1e-5 within
# 50 updates, where the backward pass overflows float32.
_CORRECTION_BOUND = 3.0


@dataclass(frozen=True)
class FixedSchedule:
    """A schedule of six numbers.

    Attributes:
        steps: Steps after the starting step.
        units: One of `UNITS`; see `pdyn.dynamics`.
        eta_start: Bandwidth of the starting step.
        eta_end: Bandwidth of the last step; the steps between are geometric.
        mix: Weight of the gradient direction at every step after the start, in [0, 1].
        temperature_start: Sinkhorn temperature of the starting step.
        temperature_end: Temperature of the last step; geometric in between.
        power: Exponent applied to X before its proximal step.
    """

    steps: int = 12
    units: str = "absolute"
    eta_start: float = 0.2
    eta_end: float = 0.02
    mix: float = 0.0
    temperature_start: float = 0.05
    temperature_end: float = 0.05
    power: float = 2.0

    def __post_init__(self):
        if self.units not in UNITS:
            raise ValueError(f"units must be one of {UNITS}.")
        if not (
            self.eta_start > 0
            and self.eta_end > 0
            and self.temperature_start > 0
            and self.temperature_end > 0
            and 0 <= self.mix <= 1
            and self.steps >= 0
        ):
            raise ValueError(f"Invalid fixed schedule {self}.")

    def per_step(self):
        """(log eta, mix logit, log temperature) of every step, each [steps + 1]."""
        count = self.steps + 1
        log_eta = torch.linspace(
            math.log(self.eta_start), math.log(self.eta_end), count
        )
        log_temperature = torch.linspace(
            math.log(self.temperature_start), math.log(self.temperature_end), count
        )
        mix = min(max(self.mix, _MIX_EPSILON), 1 - _MIX_EPSILON)
        mix_logit = torch.full((count,), math.log(mix / (1 - mix)))
        return log_eta, mix_logit, log_temperature

    def __call__(self, frames):
        log_eta, mix_logit, log_temperature = (
            value.to(frames.A) for value in self.per_step()
        )
        return _steps(
            frames,
            self.units,
            log_eta,
            mix_logit,
            log_temperature,
            self.power,
            exact_mix=self.mix,
        )

    def to_dict(self):
        return asdict(self)


# The proximal coset flow's doubly stochastic track with its correction network removed:
# its default bandwidths, temperature, power and number of steps, and no gradient term.
MODEL3_TRACK = FixedSchedule()


def _steps(frames, units, log_eta, mix_logit, log_temperature, power, exact_mix=None):
    """`Steps` from per-step values, [steps + 1] shared or [batch, steps + 1] per pair.

    Args:
        frames: `Spectra` of the batch.
        units: One of `UNITS`.
        log_eta: Log bandwidth, or log of its multiplier in "scale" or "residual" units.
        mix_logit: Logit of the mix.
        log_temperature: Log temperature.
        power: Exponent of X before its proximal step.
        exact_mix: A fixed schedule's mix. Given, it replaces sigmoid(mix_logit), so a mix
            of exactly 0 or 1 does not pick up the clamp of the logit.
    """
    batch = len(frames.A)
    log_eta, mix_logit, log_temperature = (
        value.expand(batch, -1) if value.dim() == 1 else value
        for value in (log_eta, mix_logit, log_temperature)
    )
    mix = (
        torch.full_like(mix_logit, exact_mix)
        if exact_mix is not None
        else torch.sigmoid(mix_logit)
    )
    return Steps(
        eta=log_eta.exp(),
        mix=mix,
        temperature=log_temperature.exp(),
        power=power,
        units=units,
    )


def instance_features(frames):
    """Seven numbers per pair that a conditional schedule may adapt to, [batch, 7].

    All are read from the normalized matrices and their spectra, never from a label:
    log n; log density of A (share of nonzero off-diagonal entries); log instance scale;
    log of the eigenvalue displacement and log of the median spacing that the scale is
    the larger of; log bulk width sqrt((|A|_F^2 - 1) / n), the spread of the eigenvalues
    other than the one of radius 1; and the spectral gap 1 - |second largest eigenvalue|.
    The logarithms are shifted by constants so that typical graphs give values near 0.
    """
    A, n = frames.A, frames.A.shape[-1]
    tiny = torch.finfo(A.dtype).tiny
    off_diagonal = 1 - torch.eye(n, dtype=A.dtype, device=A.device)
    density = ((A.abs() > 1e-6) * off_diagonal).sum(dim=(-2, -1)) / (n * (n - 1))
    displacement = (frames.values_a - frames.values_b).square().mean(dim=-1).sqrt()
    spacing = frames.spacing
    bulk = ((A.square().sum(dim=(-2, -1)) - 1).clamp_min(tiny) / n).sqrt()
    magnitudes = frames.values_a.abs().sort(dim=-1, descending=True).values
    gap = 1 - magnitudes[:, 1]
    columns = (
        math.log(n) - math.log(64.0),
        density.clamp_min(tiny).log() + 2.0,
        frames.scale.log() + 4.0,
        displacement.clamp_min(1e-6).log() + 4.0,
        spacing.clamp_min(1e-6).log() + 5.0,
        bulk.log() + 2.0,
        gap,
    )
    return torch.stack(
        [
            torch.as_tensor(column, dtype=A.dtype, device=A.device).expand(len(A))
            for column in columns
        ],
        dim=-1,
    )


class GlobalSchedule(nn.Module):
    """One learned bandwidth, mix and temperature per step, shared by every pair.

    Attributes:
        log_eta: Log bandwidth (or log multiple of the instance scale) per step.
        mix_logit: Logit of the mix per step.
        log_temperature: Log temperature per step.
    """

    def __init__(self, start=MODEL3_TRACK):
        """Start from the values of a `FixedSchedule`; `start.units` and `start.power` stay.

        Args:
            start: The fixed schedule whose per-step values initialize the parameters.
        """
        super().__init__()
        self.units = start.units
        self.power = start.power
        log_eta, mix_logit, log_temperature = start.per_step()
        self.log_eta = nn.Parameter(log_eta)
        self.mix_logit = nn.Parameter(mix_logit)
        self.log_temperature = nn.Parameter(log_temperature)

    @property
    def steps(self):
        return len(self.log_eta) - 1

    def per_pair(self, frames):
        """(log eta, mix logit, log temperature), each [batch, steps + 1]."""
        batch = len(frames.A)
        return tuple(
            value[None].expand(batch, -1)
            for value in (self.log_eta, self.mix_logit, self.log_temperature)
        )

    def forward(self, frames):
        return _steps(frames, self.units, *self.per_pair(frames), self.power)


class ConditionalSchedule(GlobalSchedule):
    """`GlobalSchedule` plus a per-pair correction from `instance_features`.

    A two-layer network maps the features to a correction of every step's three settings,
    squashed by a tanh into [-_CORRECTION_BOUND, _CORRECTION_BOUND]. Its last layer starts
    at zero, so an untrained conditional schedule equals the global schedule it starts
    from, and any difference after training comes from learning.
    """

    def __init__(self, start=MODEL3_TRACK, hidden=64):
        """Build the schedule.

        Args:
            start: The fixed schedule whose per-step values initialize the shared part.
            hidden: Width of the network's hidden layers.
        """
        super().__init__(start)
        outputs = _SETTINGS * (self.steps + 1)
        self.network = nn.Sequential(
            nn.Linear(FEATURES, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, outputs),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def per_pair(self, frames):
        shared = super().per_pair(frames)
        raw = self.network(instance_features(frames)).view(
            len(frames.A), _SETTINGS, self.steps + 1
        )
        # The tanh has slope 1 at 0, so the bound leaves small corrections and the
        # gradient at initialization unchanged.
        correction = _CORRECTION_BOUND * torch.tanh(raw / _CORRECTION_BOUND)
        return tuple(base + correction[:, index] for index, base in enumerate(shared))


SCHEDULES = {"global": GlobalSchedule, "conditional": ConditionalSchedule}


def load_schedule(checkpoint, device="cpu"):
    """Rebuild a learned schedule from a checkpoint written by `train.py`.

    Args:
        checkpoint: Path of best.pt or last.pt.
        device: Device to put the schedule on.
    """
    state = read_state(checkpoint)
    start = FixedSchedule(**state["start"])
    schedule = SCHEDULES[state["schedule"]](start, **state.get("schedule_options", {}))
    schedule.load_state_dict(state["model"])
    return schedule.to(device).eval()
