"""Active-space selection and the qubit count it implies.

THE FINDING THAT SHAPES THIS MODULE. The brief's qubit budgets are "5 -> 10 -> 15
qubits, mirroring the source paper's scaling". Those are the source paper's
GENERATOR widths (``n_qb``), where any integer is fine. Here they are register
sizes for a fermionic Hamiltonian, and under Jordan-Wigner

    n_qubits = 2 x n_active_orbitals

which is always EVEN. 5 and 15 qubits are therefore not reachable at all, and 10
is reachable only as CAS(*, 5). Treating the budgets as exact targets would make
two thirds of the axis empty; treating them as CEILINGS keeps the intended
progression and reports what was actually realised:

    budget  5 -> 2 active orbitals ->  4 qubits
    budget 10 -> 5 active orbitals -> 10 qubits
    budget 15 -> 7 active orbitals -> 14 qubits

``ActiveSpace.n_qubits`` is the realised count and ``SweepCell`` carries both, so
no table ever claims a 15-qubit run that was really 14.

Parity and Bravyi-Kitaev need the same 2 x n_orbitals qubits as JW; parity alone
admits the standard two-qubit reduction (fixing the two conserved-particle-number
qubits), giving 2 x n_orbitals - 2. That reduction is offered here because it is
the one cheap way to hit an ODD... no: it gives even - 2, still even. It is
offered because it saves two qubits, not because it changes reachable parity.
Z2-symmetry tapering can remove a molecule-dependent number of further qubits,
which cannot be predicted from the formula alone, so it is deliberately NOT
modelled here -- a predicted count that tapering might improve on is reported as
the honest upper bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

#: A BACKEND LIMITATION, measured against PennyLane 0.45.1, that constrains which
#: active spaces are actually constructible.
#:
#: ``qml.qchem.molecular_hamiltonian`` **silently ignores the active space whenever
#: the frozen core is empty** (``n_core == 0``) and the active space is a strict
#: subset of the basis: it returns the FULL space instead, with no warning. Measured
#: on H2O/6-31G (10 electrons, 13 orbitals):
#:
#:      CAS(10,7)  core=0  ->  26 qubits   (requested 14 -- SILENTLY IGNORED)
#:      CAS(8,7)   core=1  ->  14 qubits   (correct)
#:      CAS(6,5)   core=2  ->  10 qubits   (correct)
#:
#: Note ``qml.qchem.active_space`` itself returns the right orbital lists in all
#: three cases; it is only ``molecular_hamiltonian`` that disregards them. This was
#: caught by ``build_hamiltonian``'s qubit-prediction cross-check, which is the
#: reason that check exists -- without it the sweep would have recorded four cells
#: at 2-5x their requested register size as though they were the requested runs.
#:
#: Consequence for the sweep: a truncated active space needs at least one core
#: orbital, i.e. ``active_electrons <= n_electrons - 2``. **H2 can therefore only
#: ever be built as its full space**, since its 2 electrons leave no core for any
#: non-zero active electron count. So H2/6-31G is constructible only as CAS(2,4) at
#: 8 qubits (no 5-qubit cell), and H2/cc-pVDZ only as its 20-qubit full space, which
#: exceeds every budget in this phase.
#:
#: Relatedly, PennyLane independently rejects an active space with no virtual
#: orbitals ("there are no virtual orbitals in the active space") -- the same
#: degenerate case ``ActiveSpace.is_degenerate`` flags.
BACKEND_IGNORES_TRUNCATION_WITHOUT_CORE: bool = True


class ActiveSpaceError(ValueError):
    """An active space that is not physically constructible for this molecule."""


class QubitMapping(StrEnum):
    """Fermion-to-qubit mapping. Qubit cost per mapping is documented in ``n_qubits_for``."""

    JORDAN_WIGNER = "jordan_wigner"
    PARITY = "parity"
    PARITY_REDUCED = "parity_reduced"
    BRAVYI_KITAEV = "bravyi_kitaev"


class ActiveSpacePolicy(StrEnum):
    """How to pick an active space inside a qubit budget.

    ``BALANCED_FRONTIER`` (default) takes roughly as many electrons as orbitals, so
    the space straddles the HOMO-LUMO gap with both occupied and virtual orbitals
    in it. This is the standard construction and the only one of the two that
    captures any correlation.

    ``FILL`` puts as many electrons as the orbitals can hold. It is kept only
    because it is the naive reading of "use the whole budget", and it is a TRAP:
    filling n orbitals with 2n electrons leaves no virtual orbital, so the active
    space has exactly one determinant and its energy is just Hartree-Fock. The
    first version of this module used it and would have reported CAS(10,5) for
    water -- a 10-qubit run with zero correlation. ``ActiveSpace.is_degenerate``
    detects that case wherever it arises.
    """

    BALANCED_FRONTIER = "balanced_frontier"
    FILL = "fill"


def n_qubits_for(n_active_orbitals: int, mapping: QubitMapping | str = QubitMapping.JORDAN_WIGNER) -> int:
    """Qubits needed to represent ``n_active_orbitals`` spatial orbitals.

    JW / parity / BK all need one qubit per spin orbital, i.e. ``2 * n_orbitals``.
    ``PARITY_REDUCED`` applies the standard two-qubit reduction. Tapering beyond
    that is molecule-dependent and not modelled (see module docstring).
    """
    mapping = QubitMapping(mapping)
    if n_active_orbitals < 1:
        raise ActiveSpaceError(f"n_active_orbitals must be >= 1, got {n_active_orbitals}")
    base = 2 * n_active_orbitals
    if mapping is QubitMapping.PARITY_REDUCED:
        if base < 3:
            raise ActiveSpaceError(
                "the two-qubit parity reduction needs more than 2 spin orbitals; "
                f"n_active_orbitals={n_active_orbitals} gives only {base}"
            )
        return base - 2
    return base


@dataclass(frozen=True)
class ActiveSpace:
    """A CAS(active_electrons, active_orbitals) choice, validated against its molecule.

    Attributes:
        active_electrons: Electrons correlated in the active space.
        active_orbitals: Spatial orbitals in the active space.
        mapping: Fermion-to-qubit mapping used for ``n_qubits``.
    """

    active_electrons: int
    active_orbitals: int
    mapping: QubitMapping = QubitMapping.JORDAN_WIGNER

    @property
    def n_qubits(self) -> int:
        """The REALISED qubit count (not the budget it was chosen under)."""
        return n_qubits_for(self.active_orbitals, self.mapping)

    def n_core_orbitals(self, n_electrons: int) -> int:
        """Doubly-occupied orbitals frozen out below the active space."""
        return (n_electrons - self.active_electrons) // 2

    def validate(self, n_electrons: int, n_spatial_orbitals: int, multiplicity: int = 1) -> None:
        """Check this active space is constructible for a molecule.

        The rules, each of which corresponds to a way PennyLane would otherwise
        fail or (worse) silently build something else:

          * electrons and orbitals both positive;
          * ``active_electrons <= 2 * active_orbitals`` -- cannot put more
            electrons in the space than it can hold;
          * ``active_electrons <= n_electrons`` -- cannot correlate electrons the
            molecule does not have;
          * ``n_electrons - active_electrons`` even -- the frozen core is doubly
            occupied, so an odd remainder has no closed-shell core;
          * ``n_core + active_orbitals <= n_spatial_orbitals`` -- the active
            orbitals have to exist above the core;
          * ``multiplicity`` consistent with ``n_electrons`` -- a singlet needs an
            even electron count, a doublet an odd one, and so on. This catches a
            mis-declared spin state, which would otherwise surface much later as a
            confusing HF failure.

        Note there is deliberately NO separate "a singlet needs an even active
        electron count" rule: given the core-parity rule and the multiplicity
        consistency rule above, it follows automatically, so enforcing it again
        would be unreachable code. (An earlier version of this module had exactly
        that dead branch; a test proved it could never fire.)

        Raises:
            ActiveSpaceError: With the specific rule that failed.
        """
        if self.active_orbitals < 1:
            raise ActiveSpaceError(f"active_orbitals must be >= 1, got {self.active_orbitals}")
        if self.active_electrons < 1:
            raise ActiveSpaceError(f"active_electrons must be >= 1, got {self.active_electrons}")
        if self.active_electrons > 2 * self.active_orbitals:
            raise ActiveSpaceError(
                f"CAS({self.active_electrons},{self.active_orbitals}) overfills: "
                f"{self.active_orbitals} spatial orbitals hold at most "
                f"{2 * self.active_orbitals} electrons"
            )
        if self.active_electrons > n_electrons:
            raise ActiveSpaceError(
                f"CAS({self.active_electrons},{self.active_orbitals}) wants more electrons "
                f"than the molecule has ({n_electrons})"
            )
        # --- spin-state checks. These come AFTER the structural ones above: for an
        # overfilled space the derived quantities below go negative and would raise a
        # confusing spin error for what is really a size error.
        unpaired = multiplicity - 1

        # The active space must be able to HOST the molecule's unpaired electrons.
        # In n_o orbitals holding n_e electrons, the most electrons that can stay
        # unpaired is min(n_e, 2*n_o - n_e): you cannot unpair more electrons than
        # you have, nor more than there are empty slots to unpair them into.
        #
        # Without this rule the validator accepted CAS(10,7) for Fe2S2's high-spin
        # S=5 state (10 unpaired electrons), where 7 orbitals can host at most 4 --
        # a physically impossible cell that would have been built and reported.
        # This is the rule that sets Tier B's real qubit floor.
        max_unpaired = min(self.active_electrons, 2 * self.active_orbitals - self.active_electrons)
        if unpaired > max_unpaired:
            raise ActiveSpaceError(
                f"multiplicity {multiplicity} needs {unpaired} unpaired electrons, but "
                f"{self.label()} can host at most {max_unpaired} "
                f"(min(active_electrons, 2*active_orbitals - active_electrons)), i.e. "
                f"multiplicity {max_unpaired + 1}. A spin state this high needs at "
                f"least {(self.active_electrons + unpaired + 1) // 2} active orbitals, "
                f"so {2 * ((self.active_electrons + unpaired + 1) // 2)} qubits."
            )

        if not self.has_virtual_orbitals(multiplicity):
            occupied = self.n_occupied_orbitals(multiplicity)
            raise ActiveSpaceError(
                f"{self.label()} at multiplicity {multiplicity} has no virtual "
                f"orbitals: {occupied} of its {self.active_orbitals} active orbitals "
                f"are occupied ({(self.active_electrons - unpaired) // 2} doubly, "
                f"{unpaired} singly), so no excitation exists inside the space and its "
                f"energy is just the reference. It needs at least {occupied + 1} active "
                f"orbitals, i.e. {2 * (occupied + 1)} qubits."
            )

        if (n_electrons - unpaired) % 2 != 0:
            raise ActiveSpaceError(
                f"multiplicity {multiplicity} implies {unpaired} unpaired electrons, "
                f"which is impossible for {n_electrons} electrons (parity mismatch) -- "
                f"check the molecule's declared spin state"
            )

        remainder = n_electrons - self.active_electrons
        if remainder % 2 != 0:
            raise ActiveSpaceError(
                f"{remainder} electrons left outside the active space is odd, so they "
                f"cannot form a doubly-occupied frozen core; active_electrons must have "
                f"the same parity as n_electrons ({n_electrons})"
            )
        n_core = remainder // 2
        if n_core + self.active_orbitals > n_spatial_orbitals:
            raise ActiveSpaceError(
                f"{n_core} core + {self.active_orbitals} active orbitals exceeds the "
                f"{n_spatial_orbitals} spatial orbitals this basis provides"
            )

    def is_full_space(self, n_electrons: int, n_spatial_orbitals: int) -> bool:
        """True if this 'active space' is really the whole space (no correlation dropped)."""
        return (
            self.active_electrons == n_electrons
            and self.active_orbitals == n_spatial_orbitals
        )

    def n_occupied_orbitals(self, multiplicity: int = 1) -> int:
        """Active orbitals holding at least one electron.

        ``(active_electrons - unpaired) / 2`` doubly-occupied orbitals plus
        ``unpaired`` singly-occupied ones. For a closed-shell space this is just
        ``active_electrons / 2``; for a high-spin space it is much larger, because
        every unpaired electron claims an orbital of its own.
        """
        unpaired = multiplicity - 1
        return (self.active_electrons - unpaired) // 2 + unpaired

    def has_virtual_orbitals(self, multiplicity: int = 1) -> bool:
        """Whether any active orbital is empty, i.e. whether excitations exist at all."""
        return self.active_orbitals > self.n_occupied_orbitals(multiplicity)

    def is_degenerate_for(self, multiplicity: int = 1) -> bool:
        """True when the space holds one determinant, so it captures NO correlation.

        The general condition is "no virtual orbitals in the active space". For a
        closed-shell space that means completely filled
        (``active_electrons >= 2 * active_orbitals``). For a HIGH-SPIN space it bites
        much earlier: with 10 electrons all unpaired, 10 active orbitals are each
        singly occupied and none is empty, so CAS(10,10) at multiplicity 11 has no
        excitations even though it is only half full by capacity.

        That open-shell case is what Fe2S2 ran into -- PennyLane refuses it with "there
        are no virtual orbitals in the active space" -- and it is why the Fe 3d manifold
        alone (10 orbitals) is not a usable active space for the high-spin reference.
        """
        return not self.has_virtual_orbitals(multiplicity)

    @property
    def is_degenerate(self) -> bool:
        """Closed-shell shorthand for ``is_degenerate_for(1)``.

        Kept for closed-shell callers; anything handling open-shell molecules must
        pass the multiplicity, or a high-spin single-determinant space will be
        reported as correlated.
        """
        return self.is_degenerate_for(1)

    def label(self) -> str:
        return f"CAS({self.active_electrons},{self.active_orbitals})"


def max_orbitals_within(
    qubit_budget: int, mapping: QubitMapping | str = QubitMapping.JORDAN_WIGNER
) -> int:
    """Most spatial orbitals whose register fits in ``qubit_budget``.

    Inverts ``n_qubits_for``. Returns 0 when even one orbital does not fit, which
    the caller must treat as "no cell here" rather than clamping up to 1.
    """
    mapping = QubitMapping(mapping)
    if qubit_budget < 1:
        raise ValueError(f"qubit_budget must be >= 1, got {qubit_budget}")
    offset = 2 if mapping is QubitMapping.PARITY_REDUCED else 0
    return max(0, (qubit_budget + offset) // 2)


def electrons_for_orbitals(
    n_active_orbitals: int,
    n_electrons: int,
    policy: ActiveSpacePolicy = ActiveSpacePolicy.BALANCED_FRONTIER,
    n_spatial_orbitals: int | None = None,
    require_frozen_core: bool = True,
) -> int:
    """How many electrons to put in ``n_active_orbitals``. Returns 0 if none works.

    THE COUPLING THAT MAKES THIS NON-OBVIOUS. The frozen core takes
    ``(n_electrons - active_electrons) / 2`` orbitals, and core + active orbitals
    must fit inside the basis. So a LARGER active electron count shrinks the core
    and thereby allows MORE active orbitals. Picking the electron count without
    reference to ``n_spatial_orbitals`` therefore throws away valid, larger spaces:
    water/STO-3G (10 electrons, 7 orbitals) admits CAS(6,5) -- 2 core + 5 active =
    7 -- but a naive "one electron per orbital" choice of 4 electrons needs 3 core
    + 5 active = 8 orbitals and does not fit, so the first version of this function
    silently fell back to CAS(4,4) and an 8-qubit run under a 10-qubit budget.

    So the electron count is chosen from the range that is actually valid:

        lower bound: n_electrons - 2 * (n_spatial_orbitals - n_active_orbitals)
                     (any fewer and the core will not fit)
        upper bound: min(n_electrons, 2 * n_active_orbitals)
                     (cannot exceed the molecule, or the space's capacity)

    restricted to counts with the same parity as ``n_electrons``, preferring the
    one closest to ``n_active_orbitals`` (a balanced, half-filled frontier space)
    and preferring non-degenerate counts over the completely filled one.

    Args:
        n_active_orbitals: Size of the active space.
        n_electrons: The molecule's total electron count.
        policy: ``BALANCED_FRONTIER`` or ``FILL`` -- see ``ActiveSpacePolicy``.
        n_spatial_orbitals: Orbitals the basis provides. Omit only when the caller
            will validate separately; without it the core-fit bound cannot be
            applied and a larger valid space may be missed.
        require_frozen_core: Enforce ``n_core >= 1`` for a strictly truncated space.
            See ``BACKEND_IGNORES_TRUNCATION_WITHOUT_CORE``. Leave this on for
            anything that will be handed to PennyLane.
    """
    policy = ActiveSpacePolicy(policy)
    capacity = 2 * n_active_orbitals

    upper = min(n_electrons, capacity)
    lower = 1
    if n_spatial_orbitals is not None:
        # Core must fit above: (n_e - a_e)/2 <= n_spatial - n_active.
        lower = max(lower, n_electrons - 2 * (n_spatial_orbitals - n_active_orbitals))
        # And, unless this IS the full space, at least one core orbital must remain,
        # or PennyLane silently builds the full space instead (see the constant).
        if require_frozen_core and n_active_orbitals < n_spatial_orbitals:
            upper = min(upper, n_electrons - 2)
    if upper < lower:
        return 0

    candidates = [
        e for e in range(lower, upper + 1) if (n_electrons - e) % 2 == 0 and e >= 1
    ]
    if not candidates:
        return 0

    if policy is ActiveSpacePolicy.FILL:
        return max(candidates)

    # Balanced: closest to one electron per orbital, non-degenerate where possible.
    non_degenerate = [e for e in candidates if e < capacity]
    pool = non_degenerate or candidates
    return min(pool, key=lambda e: (abs(e - n_active_orbitals), e))


def largest_active_space_within(
    qubit_budget: int,
    n_electrons: int,
    n_spatial_orbitals: int,
    mapping: QubitMapping | str = QubitMapping.JORDAN_WIGNER,
    multiplicity: int = 1,
    policy: ActiveSpacePolicy = ActiveSpacePolicy.BALANCED_FRONTIER,
    require_frozen_core: bool = BACKEND_IGNORES_TRUNCATION_WITHOUT_CORE,
) -> ActiveSpace | None:
    """The biggest valid active space fitting a qubit budget -- Tier A's default policy.

    Takes as many orbitals as the budget allows (capped by what the basis provides),
    then picks the electron count with ``electrons_for_orbitals``. Shrinks the
    orbital count if the implied frozen core would not fit underneath.

    This is defensible for CLOSED-SHELL molecules, where the frontier orbitals are
    unambiguous and a balanced space around the HOMO-LUMO gap is the standard
    construction. It is NOT defensible for Tiers B/C: for an open-shell
    transition-metal centre the active space must be built around specific d
    orbitals, and taking the frontier ones by energy order can exclude exactly the
    orbitals that matter. Those tiers must state their active spaces explicitly,
    which is why ``molecules_in_tier`` refuses them for now.

    A truncated space also needs a non-empty frozen core, or the backend ignores
    the truncation entirely (``BACKEND_IGNORES_TRUNCATION_WITHOUT_CORE``). For a
    2-electron molecule that leaves only the full space, so H2 yields a cell only
    where its full space fits the budget.

    Returns:
        The active space, or ``None`` if no valid space fits the budget.
    """
    mapping = QubitMapping(mapping)
    orbitals = min(max_orbitals_within(qubit_budget, mapping), n_spatial_orbitals)

    while orbitals >= 1:
        electrons = electrons_for_orbitals(
            orbitals, n_electrons, policy, n_spatial_orbitals, require_frozen_core
        )
        if electrons >= 1:
            candidate = ActiveSpace(electrons, orbitals, mapping)
            try:
                candidate.validate(n_electrons, n_spatial_orbitals, multiplicity)
            except ActiveSpaceError:
                pass
            else:
                return candidate
        orbitals -= 1
    return None
