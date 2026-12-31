"""Isotropic engineering materials and elastic-constant conversions.

The module exposes the immutable :class:`EngineeringMaterial` record together
with three keyword-only factories that convert between the common isotropic
elastic constant pairs:

* :func:`material_from_young_poisson` takes Young's modulus ``E`` and
  Poisson's ratio ``nu``;
* :func:`material_from_lame` takes the first Lame parameter ``lambda`` and the
  shear modulus ``G``;
* :func:`material_from_bulk_shear` takes the bulk modulus ``K`` and the shear
  modulus ``G``.

Every conversion is evaluated with :class:`fractions.Fraction` arithmetic on
the exact binary64 inputs and only rounded once, at the output boundary.  This
eliminates catastrophic cancellation both near the incompressible limit
``nu -> 0.5`` (where ``K`` and ``lambda`` grow without bound) and near the
auxetic limit ``nu -> -1`` (where ``G`` grows without bound), as well as in
conversions from ``(K, G)`` when ``K >> G``.  Poisson's ratio is restricted to
the open interval ``(-1 + 1e-9, 0.5 - 1e-9)`` so every elastic modulus remains
finite and strictly positive.  Inputs and outputs must be finite non-bool
numbers; non-zero values must be normal binary64 values and stay below
``sys.float_info.max / 2``, leaving headroom for downstream arithmetic.
Overflow, subnormal underflow and invalid values raise
:class:`catory.errors.ModelError`.

Validation scope
----------------
``EngineeringMaterial.__post_init__`` validates every field and checks the
elastic identities among ``E``, ``nu``, ``G``, ``K`` and ``lambda`` within a
small relative tolerance (loosened near ``nu = 0.5`` by the conditioning of
``K = E / (3 (1 - 2 nu))``).  ``to_dict()`` repeats the validation with strict
storage types (exact ``float`` values, no subclasses or integers) and returns
a JSON-serialisable dictionary.  Direct construction with a modulus that does
not match the other elastic constants is therefore rejected.

The preset materials below are nominal engineering-handbook values for
prototyping, examples and verification only.  They are NOT code-certified or
design values; consult the governing material or product standard for design.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import math
import sys
import unicodedata

from .errors import ModelError
from .material import Material

_MIN_NORMAL = sys.float_info.min
# Keep a factor-of-two headroom below binary64 overflow so that downstream
# sums such as 2*G*(1 + nu) or 3*K do not overflow immediately.
_MAX_MAGNITUDE = sys.float_info.max / 2.0
_NU_LOWER = -1.0 + 1e-9
_NU_UPPER = 0.5 - 1e-9
_NAME_LIMIT = 128
_ELASTIC_REL_BASE = 1e-12
_ELASTIC_NU_FACTOR = 1e-14


def _validate_name(value, *, uploaded=False):
    if uploaded:
        if type(value) is not str:
            raise ModelError("name must be a string")
    elif not isinstance(value, str):
        raise ModelError(f"name must be a string ({type(value).__name__})")
    if not value:
        raise ModelError("name must not be empty")
    if len(value) > _NAME_LIMIT:
        raise ModelError(f"name must be at most {_NAME_LIMIT} characters")
    for character in value:
        if (not character.isprintable()
                or unicodedata.category(character).startswith("C")):
            raise ModelError("name must contain only printable characters")
    return value


def _number(value, name, *, uploaded=False):
    """Validate a finite real number, returning a normal-or-zero float."""
    zero = False
    if uploaded:
        if type(value) is not float:
            raise ModelError(f"{name} must be a finite float")
        result = value
        zero = result == 0.0
    else:
        if isinstance(value, (str, bytes, bytearray, bool)):
            raise ModelError(
                f"{name} must be a finite number ({type(value).__name__})")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ModelError(f"{name} must be finite")
        try:
            zero = value == 0
            # Compare before converting so non-zero magnitudes that would
            # round to zero (including negative ones) are still detected.
            value < 0
        except (TypeError, ValueError, ArithmeticError):
            raise ModelError(
                f"{name} must be a finite number "
                f"({type(value).__name__})") from None
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ModelError(
                f"{name} must be a finite number "
                f"({type(value).__name__})") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite")
    if zero:
        return 0.0
    if result == 0.0:
        raise ModelError(f"{name} underflows binary64")
    magnitude = abs(result)
    if magnitude < _MIN_NORMAL:
        raise ModelError(f"{name} underflows binary64")
    if magnitude > _MAX_MAGNITUDE:
        raise ModelError(
            f"{name} exceeds the safe binary64 magnitude "
            f"(sys.float_info.max / 2)")
    return result


def _positive(value, name, *, uploaded=False):
    result = _number(value, name, uploaded=uploaded)
    if not result > 0.0:
        raise ModelError(f"{name} must be greater than zero")
    return result


def _nonnegative(value, name, *, uploaded=False):
    if not uploaded and not isinstance(
            value, (str, bytes, bytearray, bool)):
        if not (isinstance(value, Decimal) and not value.is_finite()):
            try:
                if value < 0:
                    raise ModelError(f"{name} must be non-negative")
            except (TypeError, ValueError, ArithmeticError):
                pass
    result = _number(value, name, uploaded=uploaded)
    if not result >= 0.0:
        raise ModelError(f"{name} must be non-negative")
    return result


def _poisson_bounds(nu, name):
    if not (_NU_LOWER < nu < _NU_UPPER):
        raise ModelError(
            f"{name} must satisfy {_NU_LOWER!r} < {name} < "
            f"{_NU_UPPER!r} (strictly bounded away from -1 and 0.5 by 1e-9)")
    return nu


def _output_fraction(value, name, *, allow_negative=False, allow_zero=False):
    """Round an exact Fraction result to a normal finite binary64 value."""
    if value == 0:
        if not allow_zero:
            raise ModelError(f"{name} must be non-zero")
        return 0.0
    if value < 0:
        if not allow_negative:
            raise ModelError(f"{name} must be positive")
    elif not allow_zero:
        # Positive non-zero is always allowed.
        pass
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ModelError(f"{name} overflows binary64") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} overflows binary64")
    magnitude = abs(result)
    if magnitude > _MAX_MAGNITUDE:
        raise ModelError(
            f"{name} exceeds the safe binary64 magnitude "
            f"(sys.float_info.max / 2)")
    if magnitude < _MIN_NORMAL:
        raise ModelError(f"{name} underflows binary64 to a subnormal value")
    return result


def _elastic_shear_tolerance(nu):
    """Relative tolerance for ``G = E / (2 (1 + nu))``.

    Near the auxetic limit ``nu -> -1`` a one-ULP change in ``nu`` is
    amplified in ``G`` by ``1 / (1 + nu)``.
    """
    return _ELASTIC_REL_BASE + _ELASTIC_NU_FACTOR / (1.0 + nu + 1e-9)


def _elastic_bulk_tolerance(nu):
    """Relative tolerance for ``K = E / (3 (1 - 2 nu))``.

    Near the incompressible limit ``nu -> 0.5`` a one-ULP change in ``nu`` is
    amplified in ``K`` by ``1 / (0.5 - nu)``.
    """
    return _ELASTIC_REL_BASE + _ELASTIC_NU_FACTOR / (_NU_UPPER - nu + 1e-9)


def _validate_elastic_consistency(E, nu, G, K, lam):
    """Check the rounded elastic constants agree with each other."""
    e_f = Fraction(E)
    nu_f = Fraction(nu)
    g_f = Fraction(G)
    k_f = Fraction(K)
    lam_f = Fraction(lam)

    one_plus_nu = 1 + nu_f
    one_minus_2nu = 1 - 2 * nu_f
    expected_g = e_f / (2 * one_plus_nu)
    tol_g = _elastic_shear_tolerance(nu)
    if abs(g_f - expected_g) > tol_g * max(abs(g_f), abs(expected_g)):
        raise ModelError(
            "shear_modulus_Pa is inconsistent with young_Pa and poisson")

    expected_k = e_f / (3 * one_minus_2nu)
    tol_k = _elastic_bulk_tolerance(nu)
    if abs(k_f - expected_k) > tol_k * max(abs(k_f), abs(expected_k)):
        raise ModelError(
            "bulk_modulus_Pa is inconsistent with young_Pa and poisson")

    residual = lam_f - (k_f - Fraction(2, 3) * g_f)
    scale = max(abs(k_f), abs(lam_f), abs(g_f))
    if abs(residual) > _ELASTIC_REL_BASE * scale:
        raise ModelError(
            "lame_lambda_Pa is inconsistent with bulk_modulus_Pa and "
            "shear_modulus_Pa")


def _validate_material(material, *, uploaded=False):
    """Validate every field, coercing numeric inputs when not uploaded."""
    _validate_name(material.name, uploaded=uploaded)
    values = {}
    for name in ("young_Pa", "shear_modulus_Pa", "bulk_modulus_Pa",
                 "density_kg_m3", "conductivity_W_mK",
                 "specific_heat_J_kgK"):
        values[name] = _positive(
            getattr(material, name), name, uploaded=uploaded)
    values["poisson"] = _poisson_bounds(
        _number(material.poisson, "poisson", uploaded=uploaded), "poisson")
    values["lame_lambda_Pa"] = _number(
        material.lame_lambda_Pa, "lame_lambda_Pa", uploaded=uploaded)
    values["thermal_expansion_1_K"] = _nonnegative(
        material.thermal_expansion_1_K, "thermal_expansion_1_K",
        uploaded=uploaded)
    yield_value = material.yield_stress_Pa
    if yield_value is None:
        values["yield_stress_Pa"] = None
    else:
        if uploaded and type(yield_value) is not float:
            raise ModelError("yield_stress_Pa must be a finite float or None")
        values["yield_stress_Pa"] = _positive(
            yield_value, "yield_stress_Pa", uploaded=uploaded)

    _validate_elastic_consistency(
        values["young_Pa"], values["poisson"],
        values["shear_modulus_Pa"], values["bulk_modulus_Pa"],
        values["lame_lambda_Pa"])

    if not uploaded:
        for name, value in values.items():
            object.__setattr__(material, name, value)
    return values


@dataclass(frozen=True)
class EngineeringMaterial:
    """Immutable isotropic engineering material in SI units.

    Elastic constants are ``young_Pa`` (``E``), ``poisson`` (``nu``),
    ``shear_modulus_Pa`` (``G``), ``bulk_modulus_Pa`` (``K``) and
    ``lame_lambda_Pa`` (the first Lame parameter).  Thermal properties are
    ``density_kg_m3``, ``conductivity_W_mK``, ``specific_heat_J_kgK`` and
    ``thermal_expansion_1_K`` (zero is allowed for idealized zero-expansion
    models).  ``yield_stress_Pa`` is optional and strictly positive when given.
    """

    name: str
    young_Pa: float
    poisson: float
    shear_modulus_Pa: float
    bulk_modulus_Pa: float
    lame_lambda_Pa: float
    density_kg_m3: float
    conductivity_W_mK: float
    specific_heat_J_kgK: float
    thermal_expansion_1_K: float
    yield_stress_Pa: float | None = None

    def __post_init__(self):
        _validate_material(self)

    def to_blood_material(self) -> Material:
        """Return the Blood ``Material`` carrying ``young`` and ``poisson``."""
        return Material(young=self.young_Pa, poisson=self.poisson)

    def to_dict(self):
        """Strict JSON-serialisable dictionary; rejects NaN, Inf and tampering."""
        values = _validate_material(self, uploaded=True)
        return {
            "name": self.name,
            "young_Pa": values["young_Pa"],
            "poisson": values["poisson"],
            "shear_modulus_Pa": values["shear_modulus_Pa"],
            "bulk_modulus_Pa": values["bulk_modulus_Pa"],
            "lame_lambda_Pa": values["lame_lambda_Pa"],
            "density_kg_m3": values["density_kg_m3"],
            "conductivity_W_mK": values["conductivity_W_mK"],
            "specific_heat_J_kgK": values["specific_heat_J_kgK"],
            "thermal_expansion_1_K": values["thermal_expansion_1_K"],
            "yield_stress_Pa": values["yield_stress_Pa"],
        }


def material_from_young_poisson(
        *,
        name="custom",
        young_Pa,
        poisson,
        density_kg_m3=7850.0,
        conductivity_W_mK=50.0,
        specific_heat_J_kgK=460.0,
        thermal_expansion_1_K=12e-6,
        yield_stress_Pa=None,
) -> EngineeringMaterial:
    """Build a material from Young's modulus ``E`` and Poisson's ratio ``nu``.

    Exact algebra:

    * ``G = E / (2 (1 + nu))``
    * ``K = E / (3 (1 - 2 nu))``
    * ``lambda = E nu / ((1 + nu) (1 - 2 nu))``

    ``lambda`` is negative for auxetic materials (``-1 < nu < 0``), zero for
    ``nu = 0`` and positive otherwise.
    """
    _validate_name(name)
    young = _positive(young_Pa, "young_Pa")
    nu = _poisson_bounds(_number(poisson, "poisson"), "poisson")
    density = _positive(density_kg_m3, "density_kg_m3")
    conductivity = _positive(conductivity_W_mK, "conductivity_W_mK")
    specific_heat = _positive(specific_heat_J_kgK, "specific_heat_J_kgK")
    expansion = _nonnegative(
        thermal_expansion_1_K, "thermal_expansion_1_K")
    yield_stress = (
        None if yield_stress_Pa is None
        else _positive(yield_stress_Pa, "yield_stress_Pa"))

    e_f = Fraction(young)
    nu_f = Fraction(nu)
    one_plus = 1 + nu_f
    one_minus_2nu = 1 - 2 * nu_f
    g_f = e_f / (2 * one_plus)
    k_f = e_f / (3 * one_minus_2nu)
    lam_f = e_f * nu_f / (one_plus * one_minus_2nu)

    shear = _output_fraction(g_f, "shear_modulus_Pa")
    bulk = _output_fraction(k_f, "bulk_modulus_Pa")
    lame = _output_fraction(
        lam_f, "lame_lambda_Pa", allow_negative=True, allow_zero=True)
    return EngineeringMaterial(
        name=name,
        young_Pa=young,
        poisson=nu,
        shear_modulus_Pa=shear,
        bulk_modulus_Pa=bulk,
        lame_lambda_Pa=lame,
        density_kg_m3=density,
        conductivity_W_mK=conductivity,
        specific_heat_J_kgK=specific_heat,
        thermal_expansion_1_K=expansion,
        yield_stress_Pa=yield_stress,
    )


def material_from_lame(
        *,
        name="custom",
        lame_lambda_Pa,
        shear_modulus_Pa,
        density_kg_m3=7850.0,
        conductivity_W_mK=50.0,
        specific_heat_J_kgK=460.0,
        thermal_expansion_1_K=12e-6,
        yield_stress_Pa=None,
) -> EngineeringMaterial:
    """Build a material from Lame parameters ``lambda`` and ``G``.

    Requires ``G > 0`` and ``K = lambda + 2 G / 3 > 0`` (equivalently
    ``3 lambda + 2 G > 0``) plus ``lambda + G > 0``.  Exact algebra:

    * ``E = G (3 lambda + 2 G) / (lambda + G)``
    * ``nu = lambda / (2 (lambda + G))``
    * ``K = lambda + 2 G / 3``

    The resulting Poisson ratio must lie strictly inside
    ``(-1 + 1e-9, 0.5 - 1e-9)``.
    """
    _validate_name(name)
    lame = _number(lame_lambda_Pa, "lame_lambda_Pa")
    shear = _positive(shear_modulus_Pa, "shear_modulus_Pa")
    density = _positive(density_kg_m3, "density_kg_m3")
    conductivity = _positive(conductivity_W_mK, "conductivity_W_mK")
    specific_heat = _positive(specific_heat_J_kgK, "specific_heat_J_kgK")
    expansion = _nonnegative(
        thermal_expansion_1_K, "thermal_expansion_1_K")
    yield_stress = (
        None if yield_stress_Pa is None
        else _positive(yield_stress_Pa, "yield_stress_Pa"))

    lam_f = Fraction(lame)
    g_f = Fraction(shear)
    k_f = lam_f + Fraction(2, 3) * g_f
    if not k_f > 0:
        raise ModelError(
            "bulk modulus K = lame_lambda_Pa + 2/3 shear_modulus_Pa "
            "must be greater than zero")
    denom = lam_f + g_f
    if not denom > 0:
        raise ModelError(
            "lame_lambda_Pa + shear_modulus_Pa must be greater than zero")
    e_f = g_f * (3 * lam_f + 2 * g_f) / denom
    nu_f = lam_f / (2 * denom)
    if not (Fraction(_NU_LOWER) < nu_f < Fraction(_NU_UPPER)):
        raise ModelError(
            f"derived poisson must satisfy {_NU_LOWER!r} < nu < "
            f"{_NU_UPPER!r} (strictly bounded away from -1 and 0.5 by 1e-9)")

    young = _output_fraction(e_f, "young_Pa")
    nu = _output_fraction(
        nu_f, "poisson", allow_negative=True, allow_zero=True)
    bulk = _output_fraction(k_f, "bulk_modulus_Pa")
    return EngineeringMaterial(
        name=name,
        young_Pa=young,
        poisson=nu,
        shear_modulus_Pa=shear,
        bulk_modulus_Pa=bulk,
        lame_lambda_Pa=lame,
        density_kg_m3=density,
        conductivity_W_mK=conductivity,
        specific_heat_J_kgK=specific_heat,
        thermal_expansion_1_K=expansion,
        yield_stress_Pa=yield_stress,
    )


def material_from_bulk_shear(
        *,
        name="custom",
        bulk_modulus_Pa,
        shear_modulus_Pa,
        density_kg_m3=7850.0,
        conductivity_W_mK=50.0,
        specific_heat_J_kgK=460.0,
        thermal_expansion_1_K=12e-6,
        yield_stress_Pa=None,
) -> EngineeringMaterial:
    """Build a material from bulk modulus ``K`` and shear modulus ``G``.

    Requires ``K > 0`` and ``G > 0``.  Exact algebra:

    * ``E = 9 K G / (3 K + G)``
    * ``nu = (3 K - 2 G) / (2 (3 K + G))``
    * ``lambda = K - 2 G / 3``

    The resulting Poisson ratio must lie strictly inside
    ``(-1 + 1e-9, 0.5 - 1e-9)``.
    """
    _validate_name(name)
    bulk = _positive(bulk_modulus_Pa, "bulk_modulus_Pa")
    shear = _positive(shear_modulus_Pa, "shear_modulus_Pa")
    density = _positive(density_kg_m3, "density_kg_m3")
    conductivity = _positive(conductivity_W_mK, "conductivity_W_mK")
    specific_heat = _positive(specific_heat_J_kgK, "specific_heat_J_kgK")
    expansion = _nonnegative(
        thermal_expansion_1_K, "thermal_expansion_1_K")
    yield_stress = (
        None if yield_stress_Pa is None
        else _positive(yield_stress_Pa, "yield_stress_Pa"))

    k_f = Fraction(bulk)
    g_f = Fraction(shear)
    e_f = 9 * k_f * g_f / (3 * k_f + g_f)
    nu_f = (3 * k_f - 2 * g_f) / (2 * (3 * k_f + g_f))
    lam_f = k_f - Fraction(2, 3) * g_f
    if not (Fraction(_NU_LOWER) < nu_f < Fraction(_NU_UPPER)):
        raise ModelError(
            f"derived poisson must satisfy {_NU_LOWER!r} < nu < "
            f"{_NU_UPPER!r} (strictly bounded away from -1 and 0.5 by 1e-9)")

    young = _output_fraction(e_f, "young_Pa")
    nu = _output_fraction(
        nu_f, "poisson", allow_negative=True, allow_zero=True)
    lame = _output_fraction(
        lam_f, "lame_lambda_Pa", allow_negative=True, allow_zero=True)
    return EngineeringMaterial(
        name=name,
        young_Pa=young,
        poisson=nu,
        shear_modulus_Pa=shear,
        bulk_modulus_Pa=bulk,
        lame_lambda_Pa=lame,
        density_kg_m3=density,
        conductivity_W_mK=conductivity,
        specific_heat_J_kgK=specific_heat,
        thermal_expansion_1_K=expansion,
        yield_stress_Pa=yield_stress,
    )


# Nominal handbook values for prototyping, examples and verification only;
# not code-certified design values.
STEEL_S355 = material_from_young_poisson(
    name="S355 steel",
    young_Pa=210e9,
    poisson=0.30,
    density_kg_m3=7850.0,
    conductivity_W_mK=45.0,
    specific_heat_J_kgK=460.0,
    thermal_expansion_1_K=12e-6,
    yield_stress_Pa=355e6,
)

ALUMINUM_6061_T6 = material_from_young_poisson(
    name="Aluminum 6061-T6",
    young_Pa=69e9,
    poisson=0.33,
    density_kg_m3=2700.0,
    conductivity_W_mK=167.0,
    specific_heat_J_kgK=896.0,
    thermal_expansion_1_K=23.6e-6,
    yield_stress_Pa=276e6,
)

TITANIUM_TI6AL4V = material_from_young_poisson(
    name="Titanium Ti-6Al-4V",
    young_Pa=113.8e9,
    poisson=0.342,
    density_kg_m3=4430.0,
    conductivity_W_mK=6.7,
    specific_heat_J_kgK=526.0,
    thermal_expansion_1_K=8.6e-6,
    yield_stress_Pa=880e6,
)

CONCRETE_C30_37 = material_from_young_poisson(
    name="Concrete C30/37",
    young_Pa=33e9,
    poisson=0.20,
    density_kg_m3=2400.0,
    conductivity_W_mK=1.7,
    specific_heat_J_kgK=880.0,
    thermal_expansion_1_K=10e-6,
    yield_stress_Pa=None,
)

COPPER_C11000 = material_from_young_poisson(
    name="Copper C11000",
    young_Pa=117e9,
    poisson=0.34,
    density_kg_m3=8940.0,
    conductivity_W_mK=391.0,
    specific_heat_J_kgK=385.0,
    thermal_expansion_1_K=16.5e-6,
    yield_stress_Pa=70e6,
)

GLASS_SODA_LIME = material_from_young_poisson(
    name="Soda-lime glass",
    young_Pa=72e9,
    poisson=0.23,
    density_kg_m3=2500.0,
    conductivity_W_mK=1.0,
    specific_heat_J_kgK=840.0,
    thermal_expansion_1_K=8.5e-6,
    yield_stress_Pa=None,
)
