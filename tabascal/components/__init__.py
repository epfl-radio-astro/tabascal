from abc import ABC, abstractmethod
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Callable, ClassVar, Dict, Iterable, List, Optional, Sequence, Type, Union
import importlib
import inspect
import pkgutil

from jax import Array
from pydantic import ValidationError

from tabascal.schema import EmptyComponentConfig, StrictConfigModel, format_validation_error


#: State keys Model supplies itself, whatever the component list holds: the
#: two visibility accumulators the components add into, zeroed at the start of
#: every forward pass (see Model.build_forward), and
#: the RMSE diagnostics. Every other state key comes from a component.
BASE_STATE_KEYS = ("vis_ast", "vis_rfi", "rmse_ast", "rmse_rfi", "rmse_gains")


class MissingStateInput(ValueError):
    """A component declares a required input that is not in the model state.

    Carries the component and key so the caller can say *why* it is missing --
    see :func:`validate_component_order`.
    """

    def __init__(self, component: str, key: str, message: str):
        self.component = component
        self.key = key
        super().__init__(message)


class ComponentOrderError(ValueError):
    """``model.components`` is incomplete or in the wrong dependency order."""


class Component(ABC):
    """Base class for all tabascal components"""

    #: Pydantic schema declaring the required/optional config inputs of this component.
    Config: ClassVar[Type[StrictConfigModel]] = EmptyComponentConfig

    # Class attributes defining component interface
    required_inputs: Dict[str, tuple] = {}
    parameter_shapes: Dict[str, tuple] = {}
    # State keys this component writes. Declared on the class so the component
    # list can be checked before any component is set up; ``setup`` then realises
    # the same keys as ``state_outputs``, which is what Model merges.
    output_shapes: Dict[str, tuple] = {}
    state_outputs: Dict[str, Array] = {}
    outputs: Dict[str, Array] = {}
    init_params: Dict[str, Array] = {}
    init_params_base: Dict[str, Array] = {}

    # Set True on components that only work in double precision (read by the
    # run-time preflight in scripts._run_tabascal_impl and by require_double).
    requires_double: bool = False

    # Set True on RFI visibility components that integrate each data-grid cell
    # in closed form, so no fine time grid is sized for them (read by rfi_grid).
    integrates_cells: bool = False

    # State keys this component leaves stale without rewriting them, e.g. the
    # RFI phase of positions it has moved. validate_component_order refuses a
    # later reader of one unless something after this component writes it again.
    invalidates: tuple = ()
    #: Refs (``"module.Class"``) of components this one must run before when both
    #: are in the model, for two that rewrite the same state key in ways that do
    #: not commute -- which the read/write declarations cannot tell apart from
    #: accumulators that do.
    runs_before: tuple = ()

    def __init__(self, config: Optional[Union[StrictConfigModel, Mapping[str, Any]]] = None):
        schema_cls = type(self).Config
        if config is None:
            try:
                config = schema_cls()
            except ValidationError as err:
                raise format_validation_error(
                    err, prefix=self.__class__.__name__, model_cls=schema_cls, component_cls=type(self)
                ) from None
        elif isinstance(config, Mapping):
            try:
                config = schema_cls.model_validate(dict(config))
            except ValidationError as err:
                raise format_validation_error(
                    err, prefix=self.__class__.__name__, model_cls=schema_cls, component_cls=type(self)
                ) from None
        elif not isinstance(config, schema_cls):
            raise TypeError(
                f"{self.__class__.__name__} expects {schema_cls.__name__} "
                f"(or a mapping), got {type(config).__name__}."
            )
        self.config: Any = config

    @abstractmethod
    def setup(self, tab_config: Any) -> None:
        """Initialize component with configuration"""
        pass

    @abstractmethod
    def build_forward(self) -> Callable:
        """Build the forward computation function"""

        def forward(params: Dict, state: Dict, constants: Dict) -> Dict:
            return state

        return forward

    @property
    def prefix(self) -> str:
        return f"_c/{self.__class__.__name__}"

    def build_constants(self) -> Dict[str, Any]:
        """Return arrays that do not change during the forward pass.

        Returns a dict of array_name -> array_value. These will be stored
        in constants as "_c/<ClassName>/array_name" by Model.__init__.
        """
        return {}

    def refine_init(self, init_params: Dict[str, Any], loss: Callable) -> Dict[str, Any]:
        """Refine the initial parameters against the data before the fit (optional).

        Called by ``Model`` once every component is set up, with the whole
        model's initial parameters and ``loss(params)``, the jitted negative log
        posterior of the observed data. Returns the parameters to start from.
        Only components that override it are called, so a model without one
        compiles no extra loss.
        """
        return init_params

    def build_set_params(self) -> Callable:
        """Build parameter sampling function (optional)"""

        def set_params(params: Dict) -> Dict:

            return params

        return set_params

    def validate_state(self, state: Dict[str, Any]) -> None:
        """Raise if a declared required input is not yet in the model state.

        Only the *keys* of ``state`` are meaningful here: this runs at assembly
        time, where the values are placeholders for keys the model supplies
        itself. Called for each component in turn by
        :func:`validate_component_order`.
        """
        name = self.__class__.__name__
        for key in self.required_inputs:
            if key not in state:
                raise MissingStateInput(
                    name,
                    key,
                    f"{name} reads the model state key '{key}', "
                    "which nothing before it in model.components produces.",
                )

    def require_double(self, config: Any) -> None:
        """Raise if this ``requires_double`` component is run in single precision.

        Some components only work in double precision: the SGP4/phase trajectory
        components (differentiable orbits). Those set ``requires_double = True``
        and call this at the top of ``setup`` so they fail with a clear message
        under single precision instead of producing silently-wrong fp32 results.
        Driven by the ``requires_double`` flag so it stays in sync with the
        run-time preflight.
        """
        if self.requires_double and config.precision != "double":
            raise ValueError(
                f"{self.__class__.__name__} requires double precision; "
                "set model.precision to 'double' in the config."
            )

    def resolved_options(self) -> Dict[str, Any]:
        """Options whose value setup decided, as the concrete values it resolved to.

        Recorded in the run's saved ``config.yaml`` so that it records what ran
        rather than, say, ``'auto'``. Called after :meth:`setup`.
        """
        return {}

    def _set_outputs(self):
        pass


def assert_attr_shape(obj, attr, shape):

    assert hasattr(obj, attr), f"{attr} does not exist."
    attr_shape = getattr(obj, attr).shape
    assert (
        attr_shape == shape
    ), f"Expected shape {shape} for {attr} but got {attr_shape}."


def is_class(obj: Any) -> bool:
    """Whether ``obj`` really is a class, on every supported Python.

    ``isinstance(obj, type)`` is not enough to guard an ``issubclass`` call. Up
    to Python 3.10 a PEP 585 alias such as ``np.ndarray[Any, np.dtype[Any]]``
    proxies ``__class__`` to its origin, so it passes that check and then makes
    ``issubclass`` raise ``TypeError: issubclass() arg 1 must be a class``.
    CPython removed the proxy in 3.11 (gh-88912), which is why the module scan
    below only ever broke on the 3.10 floor -- and it scans real module
    namespaces, where ``numpy.typing.NDArray`` was exactly such an alias.

    ``type(obj)`` is never proxied, so asking whether the *real* metaclass is a
    metaclass is stable across versions.
    """
    return issubclass(type(obj), type)


@lru_cache(maxsize=1)
def in_tree_components() -> Dict[str, type]:
    """Every concrete component shipped with tabascal, keyed by config reference.

    The keys are the ``"module.Class"`` strings ``model.components`` is written
    in, so they can be quoted straight back at the user. Abstract bases are left
    out -- they cannot be listed in a config.
    """
    found: Dict[str, type] = {}
    for info in pkgutil.iter_modules(__path__):
        module = importlib.import_module(f"{__name__}.{info.name}")
        for name, obj in vars(module).items():
            # A module namespace holds far more than classes -- type aliases,
            # constants, functions -- so this must survive every one of them.
            if (
                is_class(obj)
                and issubclass(obj, Component)
                and obj is not Component
                # Skip re-exports, so each class is named by the module it lives in.
                and obj.__module__ == module.__name__
                and not inspect.isabstract(obj)
            ):
                found[f"{info.name}.{name}"] = obj
    return found


@lru_cache(maxsize=1)
def state_key_producers() -> Dict[str, List[str]]:
    """Map each state key to the in-tree components that write it."""
    producers: Dict[str, List[str]] = {}
    for ref, cls in in_tree_components().items():
        for key in cls.output_shapes:
            producers.setdefault(key, []).append(ref)
    return producers


def component_outputs(component) -> List[str]:
    """The state keys a component writes.

    ``state_outputs`` is what ``Model`` actually merges into the state, so it
    wins once ``setup`` has run. Before that -- or for a component checked
    without an observation to set it up against -- the class-level
    ``output_shapes`` declaration is the same list.
    """
    outputs = getattr(component, "state_outputs", None)
    if not outputs:
        outputs = getattr(component, "output_shapes", None) or {}
    return list(outputs)


def component_ref(component) -> str:
    """The ``"module.Class"`` string a component is written as in a config."""
    cls = component if isinstance(component, type) else type(component)
    for ref, known in in_tree_components().items():
        if known is cls:
            return ref
    return f"{cls.__module__}.{cls.__name__}"


def _describe_missing(
    exc: MissingStateInput,
    components: Sequence[Any],
    index: int,
    source_indices: Optional[Sequence[int]] = None,
) -> str:
    """Turn a missing state key into an actionable message.

    The two failure modes read very differently to a user: a component that is
    not in the list at all has to be added, whereas one that is there but later
    only has to be moved. Say which.

    ``source_indices`` marks a list that was put in dependency order for the
    user (see :func:`validate_component_order`). Its order is not theirs to fix,
    so the message only says what is missing, not where it should go.
    """
    orig = lambda k: source_indices[k] if source_indices is not None else k
    name = component_ref(components[index])
    if source_indices is None:
        nothing = "nothing before it produces"
        add = f"add one before '{name}'"
    else:
        nothing = "no component in model.components produces"
        add = "add one"
    # Only producers that write it on the grid it is read on, when any do:
    # offering a fine-grid producer to a data-grid reader trades one error for
    # another.
    wanted = tuple(getattr(components[index], "required_inputs", {}).get(exc.key, ()))

    def on_grid(producer) -> bool:
        shape = getattr(producer, "output_shapes", {}).get(exc.key)
        return not wanted or shape is None or tuple(shape) == wanted

    later = [
        (i, comp)
        for i, comp in enumerate(components[index + 1 :], start=index + 1)
        if exc.key in component_outputs(comp)
    ]
    where = f"model.components[{orig(index)}]"

    if any(on_grid(comp) for _, comp in later):
        listed = ", ".join(
            f"'{component_ref(comp)}' (model.components[{orig(i)}])"
            for i, comp in later if on_grid(comp)
        )
        return (
            f"{where} '{name}' reads the model state key '{exc.key}', which is "
            f"produced by {listed}, listed after it. The components are in the "
            f"wrong order: move the producer before '{name}'."
        )

    producers = state_key_producers().get(exc.key, [])
    on_grid_producers = [ref for ref in producers if on_grid(in_tree_components()[ref])]
    if later:
        # Only producers on the other grid are listed, so moving one would
        # trade this error for _check_grid's: name the grid, not the order.
        i, comp = later[0]
        written = tuple(comp.output_shapes[exc.key])
        listed = ", ".join(f"'{ref}'" for ref in on_grid_producers)
        instead = f" Use one that does, such as {listed}, before '{name}'." if listed else ""
        return (
            f"{where} '{name}' reads the model state key '{exc.key}' on the "
            f"{_grid_name(wanted)} {wanted}, which nothing before it produces. "
            f"'{component_ref(comp)}' (model.components[{orig(i)}]) writes it, but on "
            f"the {_grid_name(written)} {written}.{instead}"
        )

    producers = on_grid_producers or producers
    if producers:
        listed = ", ".join(f"'{ref}'" for ref in producers)
        absent = (
            "which is not in model.components"
            if len(producers) == 1
            else "none of which are in model.components"
        )
        return (
            f"{where} '{name}' reads the model state key '{exc.key}', which "
            f"{nothing}. It is produced by {listed}, {absent} -- {add}."
        )
    return (
        f"{where} '{name}' reads the model state key '{exc.key}', which {nothing} "
        "and which no component in tabascal.components writes. Check the "
        f"spelling of '{exc.key}' in {name}.required_inputs."
    )


def _describe_stale(
    components: Sequence[Any],
    maker: int,
    index: Optional[int],
    key: str,
    source_indices: Optional[Sequence[int]] = None,
) -> str:
    """Say which component left ``key`` stale before ``components[index]`` reads it.

    ``index`` is ``None`` when nothing in the list reads ``key`` but the model
    records it at the end of the forward pass. The suggestions are the in-tree
    producers of ``key`` that compute it from the state, which is what
    recomputing it after ``maker`` means, on the grid ``maker`` works on.
    """
    orig = lambda k: source_indices[k] if source_indices is not None else k
    grid = _grid_name(
        [d for shape in getattr(components[maker], "output_shapes", {}).values() for d in shape]
    )
    recompute = [
        ref for ref, cls in in_tree_components().items()
        if key in cls.output_shapes and cls.required_inputs and not cls.invalidates
        and _grid_name(cls.output_shapes[key]) == grid
    ]
    instead = (
        " Add " + " or ".join(f"'{ref}'" for ref in recompute) + " to model.components."
        if recompute else ""
    )
    reader = (
        "The model records"
        if index is None
        else f"model.components[{orig(index)}] '{component_ref(components[index])}' reads"
    )
    return (
        f"{reader} the model state key '{key}', which '{component_ref(components[maker])}' "
        f"(model.components[{orig(maker)}]) leaves stale, and nothing in "
        f"model.components computes it again.{instead}"
    )


#: The dimensions of the fine grid the Fine RFI components pass between them.
_FINE_DIMS = ("n_freq_fine", "n_time_fine")


def _grid_name(shape) -> str:
    return "fine grid" if any(d in _FINE_DIMS for d in shape) else "data grid"


def rfi_grid(classes: Iterable[type]):
    """The grid a model's RFI components exchange state on.

    ``"fine"`` when any of them reads or writes a fine-grid array, ``"data"``
    when none does and one declares ``integrates_cells``, and ``None`` when
    there is no RFI chain to speak of.
    """
    classes = list(classes)
    shapes = [
        shape for cls in classes
        for shape in (*cls.required_inputs.values(), *cls.output_shapes.values())
    ]
    if any(d in _FINE_DIMS for shape in shapes for d in shape):
        return "fine"
    if any(getattr(cls, "integrates_cells", False) for cls in classes):
        return "data"
    return None


def _check_grid(
    components,
    producer: int,
    consumer: int,
    key: str,
    shape,
    source_indices: Optional[Sequence[int]] = None,
) -> None:
    """Raise if ``key`` is read with a different shape from the one it was written with.

    The order check alone compares key names, and the fine-grid and data-grid
    RFI components share theirs, so a mixed chain would assemble and then fail
    inside the traced forward pass.
    """
    written = getattr(components[producer], "output_shapes", {}).get(key)
    if written is None or tuple(written) == tuple(shape):
        return
    orig = lambda k: source_indices[k] if source_indices is not None else k
    name = component_ref(components[consumer])
    raise ComponentOrderError(
        f"model.components[{orig(consumer)}] '{name}' reads the model state key '{key}' "
        f"on the {_grid_name(shape)} {tuple(shape)}, but "
        f"'{component_ref(components[producer])}' (model.components[{orig(producer)}]) "
        f"writes it on the {_grid_name(written)} {tuple(written)}. The RFI "
        "components must share a grid: the Fine trajectory and signal (e.g. "
        "trajectory.FixedOrbitFine, rfi_signal.ComplexRFIVarAntFine) with an "
        "rfi_vis.RiemannVis*Fine, or trajectory.FixedOrbit with "
        "rfi_signal.ComplexRFIVarAnt or ComplexRFIConstAnt and rfi_vis.AnalyticVis."
    )


def dependency_order(classes: Sequence[type]) -> List[int]:
    """The order to run ``classes`` in, as indices into it: each after what it reads.

    Read from the classes' declarations alone, so it needs no observation. A
    component that reads a state key runs after every component that writes it
    without reading it. One that also writes the key it reads accumulates into
    it (``GPVisAst`` and ``DiscreteSkyVis`` add into ``vis_ast``), and is not
    ordered against the others that do; one that only reads it runs after all
    of them, as the gains run after every sky and RFI term. A component runs
    after any that name it in ``runs_before``.

    The sort is stable: of the components free to run next, the one listed
    first does, so a list already in a valid order comes back as it was. A key
    nothing writes is left for :func:`validate_component_order` to report, and
    so is a key read after a component that ``invalidates`` it.
    """
    import heapq

    classes = list(classes)
    reads = [set(getattr(cls, "required_inputs", {})) for cls in classes]
    writes = [set(getattr(cls, "output_shapes", {})) for cls in classes]
    stales = [set(getattr(cls, "invalidates", ())) for cls in classes]

    after: List[set] = [set() for _ in classes]
    for i in range(len(classes)):
        for key in reads[i]:
            for j in range(len(classes)):
                if j == i or key not in writes[j]:
                    continue
                accumulates_j = key in reads[j]
                accumulates_i = key in writes[i]
                if not accumulates_j or not accumulates_i:
                    after[i].add(j)
            # A key another component leaves stale is read after it, so that
            # validate_component_order sees the read and can ask for the key to
            # be computed again rather than let the stale value through.
            for j in range(len(classes)):
                if j != i and key in stales[j]:
                    after[i].add(j)

    refs = [component_ref(cls) for cls in classes]
    for i, cls in enumerate(classes):
        for ref in getattr(cls, "runs_before", ()):
            for j in range(len(classes)):
                if j != i and refs[j] == ref:
                    after[j].add(i)

    waiting_on = [len(deps) for deps in after]
    unblocks: List[List[int]] = [[] for _ in classes]
    for i, deps in enumerate(after):
        for j in deps:
            unblocks[j].append(i)
    ready = [i for i, n in enumerate(waiting_on) if n == 0]
    heapq.heapify(ready)
    order: List[int] = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for k in unblocks[i]:
            waiting_on[k] -= 1
            if waiting_on[k] == 0:
                heapq.heappush(ready, k)
    if len(order) != len(classes):
        stuck = [component_ref(classes[i]) for i in range(len(classes)) if i not in order]
        raise ComponentOrderError(
            "model.components cannot be put in dependency order: "
            f"{', '.join(stuck)} each read a state key another of them writes."
        )
    return order


def validate_component_order(
    components: Sequence[Any],
    initial_state_keys: Iterable[str] = (),
    *,
    source_indices: Optional[Sequence[int]] = None,
) -> None:
    """Check a ``model.components`` list against the components' declarations.

    Walks the list in order, tracking which state keys exist by the time each
    component runs -- ``initial_state_keys`` plus the outputs of everything
    before it -- and raises :class:`ComponentOrderError` on the first component
    whose ``required_inputs`` are not all there, or that reads a key a component
    before it ``invalidates`` with nothing in between writing it again. A key
    still stale after the last component is refused too, since the model
    records the final state. Runs on
    constructed components whether or not they have been set up, so the whole
    list is checked before any of it is traced; without it a missing or
    mis-ordered component surfaced only as a ``KeyError`` on a state key from
    inside the JIT-ed forward pass.

    ``source_indices`` is for a list the caller put in dependency order:
    ``source_indices[i]`` is where ``components[i]`` was in the list as written.
    Messages then cite those positions and, since the order is not the user's
    to fix, do not ask for a component to be moved or added "before" another.
    """
    # A component listed after one it must run before (its ``runs_before``). A
    # sorted list never has one; a list handed to Model as written can.
    refs = [component_ref(comp) for comp in components]
    for later, comp in enumerate(components):
        for earlier in range(later):
            if refs[earlier] in getattr(comp, "runs_before", ()):
                where = source_indices or range(len(components))
                raise ComponentOrderError(
                    f"model.components[{where[later]}] ({refs[later]}) must run before "
                    f"model.components[{where[earlier]}] ({refs[earlier]}): both rewrite the "
                    "same state and do not commute. List it first."
                )
    state = dict.fromkeys(initial_state_keys)
    initial = set(state)
    # The component that last wrote each key, beyond those the model supplies.
    written: Dict[str, int] = {}
    # Keys a component left stale, and which one, until something writes them again.
    stale: Dict[str, int] = {}
    for index, comp in enumerate(components):
        try:
            comp.validate_state(state)
        except MissingStateInput as exc:
            raise ComponentOrderError(
                _describe_missing(exc, components, index, source_indices=source_indices)
            ) from None
        for key, shape in getattr(comp, "required_inputs", {}).items():
            if key in stale:
                raise ComponentOrderError(
                    _describe_stale(components, stale[key], index, key, source_indices)
                )
            if key in written:
                _check_grid(
                    components,
                    written[key],
                    index,
                    key,
                    shape,
                    source_indices=source_indices,
                )
        state.update(dict.fromkeys(component_outputs(comp)))
        written.update(
            (key, index) for key in component_outputs(comp) if key not in initial
        )
        for key in component_outputs(comp):
            stale.pop(key, None)
        stale.update((key, index) for key in getattr(comp, "invalidates", ()))
    # The model records the final state (rfi_phase among it), so a key still
    # stale here would be recorded stale even when no component reads it.
    for key, maker in stale.items():
        raise ComponentOrderError(
            _describe_stale(components, maker, None, key, source_indices)
        )
