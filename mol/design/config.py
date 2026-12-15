"""One resolved view of ``data.design``.

WHY THIS EXISTS
---------------
`data.design` used to be 34 flat keys. Which mode read which was
discoverable only by grepping, and three bugs came out of that: a knob
documented "generate only" was read on the abselector path, `crop_to_fv`
was set on a corpus with no Fv to trim, and the shape weights were
applied to samples that could never realise them.

The config is now nested by mode, and this class is the only thing that
knows the shape of it. Call sites ask *questions* -- "is design on?",
"which mode?", "what is this mode's design rate?" -- instead of indexing
a dict and hoping the key is where they remember.

ONE MODE AT A TIME
------------------
``task_mode`` holds every mode, each with its own ``enable``. Exactly one
may be on -- neither two nor none. Two is refused rather than resolved by
precedence, and none is refused rather than defaulted: both a precedence
rule and a default mode are invisible in the config file, so a run would
train a different task than the file appears to describe.
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Optional

#: Modes in the order they are offered. The order is the tie-break in
#: error messages only -- never a precedence, see the module docstring.
MODES: tuple[str, ...] = ("abselector", "generate")


class DesignConfigError(ValueError):
    """A design config that cannot be resolved to one task."""


class DesignConfig:
    """Resolved ``data.design``: the active mode, and its knobs.

    Accepts the nested form and is read-only. Construct with
    :meth:`from_configs` when you have the whole config object, or call
    it directly with the ``design`` mapping.
    """

    def __init__(self, raw: Optional[Mapping[str, Any]] = None,
                 validate: bool = True):
        self._raw = dict(raw or {})
        modes = self._raw.get("task_mode") or {}
        # `to_dict()` where available: a ConfigDict is not a plain Mapping
        # and silently yields attribute access instead of items.
        self._modes = {
            name: dict(spec.to_dict() if hasattr(spec, "to_dict") else spec)
            for name, spec in (modes.items() if hasattr(modes, "items") else [])
        }
        if validate:
            self.validate()

    # ---- construction ----------------------------------------------------
    @classmethod
    def from_configs(cls, configs: Any, validate: bool = True) -> "DesignConfig":
        """Pull `data.design` out of a whole config object."""
        try:
            raw = configs.data.design
        except AttributeError:
            raw = (configs or {}).get("data", {}).get("design", {})
        if hasattr(raw, "to_dict"):
            raw = raw.to_dict()
        return cls(raw, validate=validate)

    # ---- the questions call sites actually ask ---------------------------
    @property
    def enabled(self) -> bool:
        """Is design on at all?"""
        return bool(self._raw.get("enable", False))

    @property
    def mode(self) -> Optional[str]:
        """The one enabled mode, or None when design is off.

        Never falls back to a default mode. `validate` refuses design-on
        with no mode chosen, so the only way this returns None is design
        being off -- which call sites test for directly.
        """
        if not self.enabled:
            return None
        on = [m for m, spec in self._modes.items() if spec.get("enable")]
        return on[0] if on else None

    @property
    def modes(self) -> Iterator[str]:
        return iter(self._modes)

    def shared(self, key: str, default: Any = None) -> Any:
        """A knob both modes use -- masking, identity, cropping, epitope."""
        value = self._raw.get(key, default)
        return default if value is None else value

    def of(self, mode: str, key: str, default: Any = None) -> Any:
        """A knob belonging to `mode`, whether or not it is the active one."""
        value = (self._modes.get(mode) or {}).get(key, default)
        return default if value is None else value

    def active(self, key: str, default: Any = None) -> Any:
        """A knob of the ACTIVE mode. `default` when no mode is on."""
        mode = self.mode
        return default if mode is None else self.of(mode, key, default)

    def block(self, mode: str) -> dict:
        """One mode's whole block, copied."""
        return dict(self._modes.get(mode) or {})

    # ---- validation ------------------------------------------------------
    def validate(self) -> None:
        """Refuse a config that does not resolve to exactly one task.

        Checked here rather than at the call site so every entry point --
        the trainer, the audit, a notebook -- refuses the same configs.
        """
        unknown = sorted(set(self._modes) - set(MODES))
        if unknown:
            raise DesignConfigError(
                f"data.design.task_mode has unknown mode(s) {unknown}; "
                f"known modes are {list(MODES)}.")
        if not self.enabled:
            return
        on = sorted(m for m, spec in self._modes.items() if spec.get("enable"))
        if len(on) > 1:
            raise DesignConfigError(
                f"data.design.enable is true and {len(on)} task modes are "
                f"enabled ({on}). Exactly one may be on -- resolving it by "
                f"precedence would train a task the config file does not "
                f"appear to describe. Disable all but one.")
        if not on:
            # No default. A mode decides what every training sample IS, and
            # the two differ enough that guessing one would train something
            # the config file does not describe -- the same argument that
            # refuses two, applied to zero.
            raise DesignConfigError(
                f"data.design.enable is true but no task mode is enabled. "
                f"Set exactly one of "
                f"{[f'data.design.task_mode.{m}.enable' for m in MODES]}.")

    def __repr__(self) -> str:
        return (f"DesignConfig(enabled={self.enabled}, mode={self.mode!r}, "
                f"modes={sorted(self._modes)})")
