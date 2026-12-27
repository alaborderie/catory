"""Immutable isotropic material properties in SI units."""

from dataclasses import dataclass

from . import _check
from .errors import ModelError


@dataclass(frozen=True)
class Material:
    """Isotropic material shared by thermal and mechanical models.

    All given properties are validated in SI units: `conductivity` in W/(m K),
    `young` in Pa, `poisson` dimensionless and `alpha` in 1/K. Give at least
    one property; `young` and `poisson` go together and `alpha` requires them.
    A material with only `conductivity` serves thermal models; one with
    `young` and `poisson` serves `PlaneModel`.
    """

    conductivity: float = None
    young: float = None
    poisson: float = None
    alpha: float = None

    def __post_init__(self):
        if self.conductivity is not None:
            k = _check.number(self.conductivity, "conductivity")
            if not k > 0:
                raise ModelError(f"conductivity must be greater than zero, got {k!r}")
            object.__setattr__(self, "conductivity", k)
        if (self.young is None) != (self.poisson is None):
            raise ModelError("young and poisson must be given together")
        if self.young is not None:
            e = _check.number(self.young, "young")
            nu = _check.number(self.poisson, "poisson")
            if not e > 0:
                raise ModelError(f"young must be greater than zero, got {e!r}")
            if not -1 < nu < 0.5:
                raise ModelError(f"poisson must satisfy -1 < poisson < 0.5, got {nu!r}")
            object.__setattr__(self, "young", e)
            object.__setattr__(self, "poisson", nu)
        if self.alpha is not None:
            if self.young is None:
                raise ModelError("alpha requires young and poisson")
            alpha = _check.number(self.alpha, "alpha")
            object.__setattr__(self, "alpha", alpha)
        if (self.conductivity is None and self.young is None
                and self.poisson is None and self.alpha is None):
            raise ModelError("give at least one material property")
