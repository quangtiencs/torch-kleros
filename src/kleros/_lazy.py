"""Lazy attributes of a namespace package (PEP 562, Python 3.7 and later).

A namespace such as :mod:`kleros.layers` re-exports names that live in private files below
it. Importing every file when the namespace is imported would make each of its names depend
on all the others; here a file is imported when one of its names is first read instead, so
``import kleros`` costs little and a build tool can tell which files a caller needs.

A namespace imports its names under ``if TYPE_CHECKING:``, for type checkers and editors,
and maps each to its module in a dict that :func:`attach` turns into the module's
``__getattr__`` and ``__dir__``.
"""

import importlib
import sys
from collections.abc import Callable, Mapping, Sequence


def attach(
    package: str, where: Mapping[str, str], public: Sequence[str]
) -> tuple[Callable[[str], object], Callable[[], list[str]]]:
    """Return ``__getattr__`` and ``__dir__`` for the namespace ``package``.

    Parameters
    ----------
    package : str
        The namespace's ``__name__``.
    where : dict of str to str
        Each lazy name, mapped to the module that defines it. A name mapped to
        ``f"{package}.{name}"`` is that module itself.
    public : sequence of str
        The namespace's ``__all__``.

    Returns
    -------
    tuple of callable
        ``__getattr__(name)``, which imports the module of ``name`` on first access and
        keeps the value in the namespace, and ``__dir__()``, which lists every name.
        A name that is not mapped is looked up as a submodule, as an import of every
        file made it an attribute before.

    Raises
    ------
    RuntimeError
        If a name of ``public`` is neither mapped nor defined in the namespace, or a
        mapped name is not in ``public``.
    """
    defined = set(vars(sys.modules[package]))
    missing = set(public) - set(where) - defined
    extra = set(where) - set(public)
    if missing or extra:
        raise RuntimeError(
            f"{package}: expected the lazy names to match __all__; got {sorted(missing)} in "
            f"__all__ without a module and {sorted(extra)} mapped but not in __all__. "
            "Fix _WHERE or __all__ in its __init__.py."
        )

    def __getattr__(name: str) -> object:
        if name in where:
            module = where[name]
            value: object = importlib.import_module(module)
            if module != f"{package}.{name}":
                value = getattr(value, name)
        elif not name.startswith("__"):
            try:
                value = importlib.import_module(f"{package}.{name}")
            except ModuleNotFoundError as error:
                if error.name != f"{package}.{name}":
                    raise
                raise AttributeError(f"module {package!r} has no attribute {name!r}") from None
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        setattr(sys.modules[package], name, value)
        return value

    def __dir__() -> list[str]:
        return sorted(set(vars(sys.modules[package])) | set(where))

    return __getattr__, __dir__
