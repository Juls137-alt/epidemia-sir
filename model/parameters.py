"""Parameters, defaults of the research example and input validation."""
from __future__ import annotations

from dataclasses import dataclass, replace

# --- Research example (sections 8.3-8.5 of the paper) -----------------------
RESEARCH_N = 100_000
RESEARCH_I0 = 10
RESEARCH_R_INIT = 0
RESEARCH_D = 10.0          # mean infectious period [days]
RESEARCH_R0 = 2.5          # basic reproduction number (dimensionless)
RESEARCH_T = 365.0         # time horizon [days]
RESEARCH_TC = 30.0         # intervention day
RESEARCH_REDUCTION = 0.5   # proportion p of transmission removed


class ParameterError(ValueError):
    """Raised when the user-supplied inputs are mathematically inconsistent."""


@dataclass(frozen=True)
class SIRParameters:
    """All inputs of one SIR simulation.

    beta0, gamma in day^-1.  Intervention: beta(t) = beta0 for t < tc and
    beta1 = beta0 (1 - p) for t >= tc (only if ``intervention`` is True).
    """
    N: float = RESEARCH_N
    I0: float = RESEARCH_I0
    R_init: float = RESEARCH_R_INIT
    gamma: float = 1.0 / RESEARCH_D
    beta0: float = RESEARCH_R0 / RESEARCH_D
    T: float = RESEARCH_T
    intervention: bool = False
    tc: float = RESEARCH_TC
    p: float = RESEARCH_REDUCTION

    @property
    def S0(self) -> float:
        return self.N - self.I0 - self.R_init

    @property
    def D(self) -> float:
        return 1.0 / self.gamma

    @property
    def R0(self) -> float:
        return self.beta0 / self.gamma

    @property
    def beta1(self) -> float:
        return self.beta0 * (1.0 - self.p)

    def beta_at(self, t: float) -> float:
        """Piecewise-constant transmission rate beta(t)."""
        if self.intervention and t >= self.tc:
            return self.beta1
        return self.beta0

    def with_intervention(self, on: bool) -> "SIRParameters":
        return replace(self, intervention=on)

    def validate(self) -> "SIRParameters":
        """Raise ParameterError with a readable message if inputs are invalid."""
        if not self.N > 0:
            raise ParameterError("La población total N debe ser positiva.")
        if self.I0 < 0 or self.R_init < 0:
            raise ParameterError("I₀ y R inicial no pueden ser negativos.")
        if self.S0 < 0:
            raise ParameterError("S₀ = N − I₀ − R inicial resulta negativo: reduzca I₀ o R inicial.")
        if not self.beta0 > 0 or not self.gamma > 0:
            raise ParameterError("β y γ deben ser estrictamente positivos.")
        if not self.T > 0:
            raise ParameterError("El tiempo de simulación debe ser positivo.")
        if not 0.0 <= self.p < 1.0:
            raise ParameterError("La reducción p debe cumplir 0 ≤ p < 1.")
        if self.intervention and not 0.0 <= self.tc <= self.T:
            raise ParameterError("El día de intervención debe estar dentro del intervalo [0, T].")
        return self


def research_parameters(intervention: bool = False) -> SIRParameters:
    """The exact example of the paper: gamma = 1/D = 0.1, beta0 = R0*gamma = 0.25."""
    gamma = 1.0 / RESEARCH_D
    return SIRParameters(N=RESEARCH_N, I0=RESEARCH_I0, R_init=RESEARCH_R_INIT,
                         gamma=gamma, beta0=RESEARCH_R0 * gamma, T=RESEARCH_T,
                         intervention=intervention, tc=RESEARCH_TC,
                         p=RESEARCH_REDUCTION).validate()
