"""A small, strict JSON-Schema subset validator (blueprint §10).

The control plane "rejects unknown fields" and requires "JSON-schema-valid
arguments" for every call (§10). Pulling in a full JSON-Schema implementation
is unnecessary for that contract, and a hand-sized validator is easier to
audit, so this module implements exactly the keywords the action envelope and
tool schemas use:

* ``type`` (single name or list) with a strict distinction between
  ``integer``, ``number`` and ``boolean``: ``True`` is never a number, and
  ``3.0`` is a ``number`` but **not** an ``integer``;
* objects: ``properties``, ``required``, ``additionalProperties`` (``false``
  or a schema), ``propertyNames``, ``minProperties``, ``maxProperties``;
* scalars: ``enum``, ``const``, ``minimum``, ``maximum``,
  ``exclusiveMinimum``, ``exclusiveMaximum``, ``minLength``, ``maxLength``,
  ``pattern`` (``re.search`` semantics with ECMA-262 ``$`` and ASCII ``\\d``/``\\w``, as in JSON Schema);
* arrays: ``items`` (single schema), ``minItems``, ``maxItems``,
  ``uniqueItems``;
* combinators: ``anyOf`` and ``oneOf``. ``oneOf`` detects a *discriminator*
  automatically when every branch is an object schema with a required
  property carrying a ``const`` (e.g. ``"op": {"const": "trim"}``); the
  matching branch is then validated alone, which yields precise errors.

Annotation keywords (``title``, ``description``, ``default``, ``examples``,
``$schema``, ``$id``, ``$comment``) are accepted and ignored. Any other keyword
makes :func:`check_schema` raise :class:`SchemaError`, so a typo in a tool
schema fails at registration time instead of silently accepting everything.

Errors are returned as strings prefixed with a JSON path such as
``$.calls[0].arguments.operations[1].end_ms``.
"""

from __future__ import annotations

import functools
import math
import re
from typing import Any, Mapping

from ..common import canonical_json

__all__ = [
    "SchemaError",
    "SUPPORTED_KEYWORDS",
    "check_schema",
    "validate",
    "is_valid",
    "json_value_errors",
    "ANNOTATION_KEYWORDS",
    "split_annotations",
    "schema_strings",
]

_ANNOTATIONS = frozenset({"title", "description", "default", "examples", "$schema", "$id", "$comment"})
#: Keywords that carry free text and never affect validation (stripped from third-party schemas, §9 R5).
ANNOTATION_KEYWORDS = _ANNOTATIONS
SUPPORTED_KEYWORDS = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "propertyNames",
        "minProperties",
        "maxProperties",
        "enum",
        "const",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "items",
        "minItems",
        "maxItems",
        "uniqueItems",
        "oneOf",
        "anyOf",
    }
) | _ANNOTATIONS

_TYPE_NAMES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})


class SchemaError(ValueError):
    """The *schema itself* is malformed or uses an unsupported keyword."""


# --------------------------------------------------------------------- types
def _type_of(value: Any) -> str:
    """JSON type name of a Python value (``integer`` is reported for ints)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _is_type(value: Any, name: str) -> bool:
    actual = _type_of(value)
    if name == "number":
        return actual in ("integer", "number")
    return actual == name


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: numbers compare by value (``2 == 2.0``), never equal to booleans (``True != 1``); arrays
    element-wise and objects key by key, recursively."""
    ta, tb = _type_of(a), _type_of(b)
    if ta in ("integer", "number") and tb in ("integer", "number"):
        return a == b
    if ta != tb:
        return False
    if ta == "array":
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if ta == "object":
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _unique_key(value: Any) -> str:
    """A text key under which JSON-equal values (and only those) collide: integral floats count as integers."""
    def norm(v: Any) -> Any:
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, list):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        return v
    return canonical_json(norm(value))


def _ecma_anchors(pattern: str) -> str:
    """``pattern`` with each unescaped ``$`` outside a character class made ``\\Z``: in JSON Schema's regex
    dialect (ECMA-262) ``$`` matches only at the very end, while Python's also matches before a final newline."""
    out, i, in_class = [], 0, False
    while i < len(pattern):
        c = pattern[i]
        if c == "\\":
            out.append(pattern[i:i + 2])
            i += 2
            continue
        if in_class:
            if c == "]":
                in_class = False
        elif c == "[":
            in_class = True
            out.append(c)
            i += 1
            for lead in ("^", "]"):  # a leading ^ negates; a ] right after the opening bracket is literal
                if i < len(pattern) and pattern[i] == lead:
                    out.append(lead)
                    i += 1
            continue
        elif c == "$":
            c = r"\Z"
        out.append(c)
        i += 1
    return "".join(out)


@functools.lru_cache(maxsize=512)
def _compile(pattern: str) -> re.Pattern[str]:
    """ECMA-262 anchors and ASCII ``\\d``/``\\w``/``\\b`` classes, as JSON Schema specifies."""
    return re.compile(_ecma_anchors(pattern), re.ASCII)


# ------------------------------------------------------------- schema check
def check_schema(schema: Any, path: str = "#") -> None:
    """Raise :class:`SchemaError` unless ``schema`` uses only supported keywords.

    The check is recursive and also validates keyword value types (e.g.
    ``required`` must be a list of strings, ``pattern`` must compile).
    """
    if isinstance(schema, bool):
        return
    if not isinstance(schema, Mapping):
        raise SchemaError(f"{path}: schema must be an object or boolean")
    unknown = set(schema) - SUPPORTED_KEYWORDS
    if unknown:
        raise SchemaError(f"{path}: unsupported schema keyword(s) {sorted(unknown)}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not types or any(t not in _TYPE_NAMES for t in types):
            raise SchemaError(f"{path}.type: invalid type {schema['type']!r}")
    for key in ("properties",):
        if key in schema:
            if not isinstance(schema[key], Mapping):
                raise SchemaError(f"{path}.{key}: must be an object")
            for name, sub in schema[key].items():
                check_schema(sub, f"{path}.{key}.{name}")
    for key in ("additionalProperties", "propertyNames", "items"):
        if key in schema:
            check_schema(schema[key], f"{path}.{key}")
    for key in ("oneOf", "anyOf"):
        if key in schema:
            if not isinstance(schema[key], list) or not schema[key]:
                raise SchemaError(f"{path}.{key}: must be a non-empty list")
            for i, sub in enumerate(schema[key]):
                check_schema(sub, f"{path}.{key}[{i}]")
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            raise SchemaError(f"{path}.required: must be a list of strings")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise SchemaError(f"{path}.enum: must be a non-empty list")
    for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if key in schema and not _is_type(schema[key], "number"):
            raise SchemaError(f"{path}.{key}: must be a number")
    for key in ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
        if key in schema and (not _is_type(schema[key], "integer") or schema[key] < 0):
            raise SchemaError(f"{path}.{key}: must be a non-negative integer")
    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        raise SchemaError(f"{path}.uniqueItems: must be a boolean")
    if "pattern" in schema:
        if not isinstance(schema["pattern"], str):
            raise SchemaError(f"{path}.pattern: must be a string")
        try:
            _compile(schema["pattern"])
        except re.error as exc:
            raise SchemaError(f"{path}.pattern: invalid regex ({exc})") from None


# -------------------------------------------------------------- JSON values
#: Deepest nesting accepted in a JSON value; deeper values are rejected before anything recurses over them.
MAX_JSON_DEPTH = 64


def json_value_errors(value: Any, path: str = "$", _depth: int = 0) -> list[str]:
    """Errors for values that are not plain JSON (non-str keys, NaN, tuples, objects...).

    Envelopes may arrive as Python dicts rather than JSON text; this guards the
    "JSON-schema-valid arguments" contract against values JSON cannot carry, and
    rejects nesting deeper than :data:`MAX_JSON_DEPTH` (which would otherwise
    exhaust the stack in later deep copies and canonical hashing).
    """
    errors: list[str] = []
    if _depth > MAX_JSON_DEPTH:
        return [f"{path}: nested deeper than {MAX_JSON_DEPTH} levels"]
    if value is None or isinstance(value, bool):
        return errors
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            errors.append(f"{path}: string is not valid Unicode (lone surrogate)")
        return errors
    if isinstance(value, int):
        if value.bit_length() > 14_000:  # about 4,300 digits: Python refuses to render it as text
            errors.append(f"{path}: integer too large")
        return errors
    if isinstance(value, float):
        if not math.isfinite(value):
            errors.append(f"{path}: non-finite number is not valid JSON")
        return errors
    if isinstance(value, list):
        for i, item in enumerate(value):
            errors.extend(json_value_errors(item, f"{path}[{i}]", _depth + 1))
            if errors and errors[-1].endswith("levels"):
                return errors
        return errors
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                errors.append(f"{path}: object key {type(k).__name__} is not a string")
                continue
            try:
                k.encode("utf-8")
            except UnicodeEncodeError:
                errors.append(f"{path}: object key is not valid Unicode (lone surrogate)")
                continue
            errors.extend(json_value_errors(v, _child(path, k), _depth + 1))
            if errors and errors[-1].endswith("levels"):
                return errors
        return errors
    errors.append(f"{path}: value of type {type(value).__name__} is not valid JSON")
    return errors


def _child(path: str, key: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        return f"{path}.{key}"
    return f"{path}[{key!r}]"


# --------------------------------------------------------------- validation
def validate(instance: Any, schema: Any, path: str = "$") -> list[str]:
    """Validate ``instance`` against ``schema``; return a list of error strings.

    An empty list means the instance is valid. The schema is assumed to have
    passed :func:`check_schema` (call it once when registering a schema).
    """
    if schema is True:
        return []
    if schema is False:
        return [f"{path}: no value is allowed here"]
    errors: list[str] = []

    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(instance, t) for t in types):
            expected = " or ".join(types)
            return [f"{path}: expected {expected}, got {_type_of(instance)}"]

    if "const" in schema and not _json_equal(instance, schema["const"]):
        errors.append(f"{path}: expected constant {schema['const']!r}, got {_shown(instance)}")
    if "enum" in schema and not any(_json_equal(instance, e) for e in schema["enum"]):
        errors.append(f"{path}: {_shown(instance)} is not one of {schema['enum']!r}")

    if _is_type(instance, "number"):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} is less than minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} is greater than maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} must be greater than {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {instance} must be less than {schema['exclusiveMaximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: string longer than maxLength {schema['maxLength']}")
        if "pattern" in schema and not _compile(schema["pattern"]).search(instance):
            errors.append(f"{path}: {_shown(instance)} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array has fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: array has more than {schema['maxItems']} items")
        if schema.get("uniqueItems"):
            seen: set[str] = set()
            for i, item in enumerate(instance):
                key = _unique_key(item)
                if key in seen:
                    errors.append(f"{path}[{i}]: duplicate item")
                seen.add(key)
        if "items" in schema:
            for i, item in enumerate(instance):
                errors.extend(validate(item, schema["items"], f"{path}[{i}]"))

    if isinstance(instance, dict):
        errors.extend(_validate_object(instance, schema, path))

    if "anyOf" in schema:
        branch_errors = [validate(instance, sub, path) for sub in schema["anyOf"]]
        if all(branch_errors):
            errors.append(f"{path}: does not match any allowed schema ({_summarise(branch_errors)})")
    if "oneOf" in schema:
        errors.extend(_validate_one_of(instance, schema["oneOf"], path))
    return errors


def _shown(instance: Any) -> str:
    """How an offending value appears in a message: numbers, booleans and null as-is, never text.

    Validation messages reach the planner as control-plane (SYSTEM) text; a string copied from
    untrusted content must not come back with that label, however short or split up it is.
    """
    if instance is None or isinstance(instance, (bool, int, float)):
        return repr(instance)
    if isinstance(instance, str):
        return f"a string of length {len(instance)}"
    return f"a value of type {_type_of(instance)}"


def is_valid(instance: Any, schema: Any) -> bool:
    return not validate(instance, schema)


def _validate_object(instance: dict, schema: Mapping[str, Any], path: str) -> list[str]:
    errors: list[str] = []
    props: Mapping[str, Any] = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in instance:
            errors.append(f"{_child(path, name)}: required property is missing")
    if "minProperties" in schema and len(instance) < schema["minProperties"]:
        errors.append(f"{path}: object has fewer than {schema['minProperties']} properties")
    if "maxProperties" in schema and len(instance) > schema["maxProperties"]:
        errors.append(f"{path}: object has more than {schema['maxProperties']} properties")
    additional = schema.get("additionalProperties", True)
    names_schema = schema.get("propertyNames")
    for key in sorted(instance, key=str):
        value = instance[key]
        child = _child(path, str(key))
        if not isinstance(key, str):
            errors.append(f"{path}: object key {type(key).__name__} is not a string")
            continue
        if names_schema is not None:
            for err in validate(key, names_schema, f"{child}<name>"):
                errors.append(err)
        if key in props:
            errors.extend(validate(value, props[key], child))
        elif additional is False:
            errors.append(f"{child}: unknown field (additionalProperties is false)")
        elif additional is not True:
            errors.extend(validate(value, additional, child))
    return errors


def _discriminator(branches: list[Any]) -> str | None:
    """Name of a property that every branch requires and pins with ``const``."""
    candidates: set[str] | None = None
    for b in branches:
        if not isinstance(b, Mapping):
            return None
        props = b.get("properties", {})
        names = {
            k for k in b.get("required", []) if isinstance(props.get(k), Mapping) and "const" in props[k]
        }
        candidates = names if candidates is None else candidates & names
        if not candidates:
            return None
    for name in sorted(candidates or ()):  # a tag shared by two branches cannot pick one branch alone
        tags = [b["properties"][name]["const"] for b in branches]
        if all(not _json_equal(x, y) for i, x in enumerate(tags) for y in tags[i + 1:]):
            return name
    return None


def _validate_one_of(instance: Any, branches: list[Any], path: str) -> list[str]:
    disc = _discriminator(branches)
    if disc is not None and isinstance(instance, dict):
        if disc not in instance:
            return [f"{_child(path, disc)}: required discriminator is missing"]
        tags = [b["properties"][disc]["const"] for b in branches]
        for tag, branch in zip(tags, branches):
            if _json_equal(instance[disc], tag):
                return validate(instance, branch, path)
        return [f"{_child(path, disc)}: {_shown(instance[disc])} is not one of {tags!r}"]
    branch_errors = [validate(instance, sub, path) for sub in branches]
    matches = sum(1 for e in branch_errors if not e)
    if matches == 1:
        return []
    if matches == 0:
        return [f"{path}: does not match any oneOf branch ({_summarise(branch_errors)})"]
    return [f"{path}: matches {matches} oneOf branches; exactly one is required"]


def _summarise(branch_errors: list[list[str]]) -> str:
    return "; ".join(f"branch {i}: {errs[0]}" for i, errs in enumerate(branch_errors) if errs)


_SUBSCHEMA_MAP_KEYS = ("properties",)
_SUBSCHEMA_KEYS = ("items", "additionalProperties", "propertyNames")
_SUBSCHEMA_LIST_KEYS = ("anyOf", "oneOf")


def split_annotations(schema: Any) -> tuple[Any, list[str]]:
    """Return ``(copy of schema without annotation keywords, every annotation value as text)``.

    Annotations (``title``, ``description``, ``default``, ``examples``, ``$schema``, ``$id``,
    ``$comment``) never change what validates, but they are free text a schema publisher controls.
    Third-party tool schemas are shown to the model without them, and their text is linted and
    ingested as untrusted (blueprint §10; ``docs/RESEARCH_2026-12.md`` §9 rule 5). Non-string
    annotation values (``default``/``examples``) are returned in canonical JSON.
    """
    texts: list[str] = []

    def walk(node: Any) -> Any:
        if not isinstance(node, Mapping):
            return node
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _ANNOTATIONS:
                texts.append(value if isinstance(value, str) else canonical_json(value))
                continue
            if key in _SUBSCHEMA_MAP_KEYS and isinstance(value, Mapping):
                out[key] = {name: walk(sub) for name, sub in value.items()}
            elif key in _SUBSCHEMA_KEYS and isinstance(value, Mapping):
                out[key] = walk(value)
            elif key in _SUBSCHEMA_LIST_KEYS and isinstance(value, list):
                out[key] = [walk(sub) for sub in value]
            elif isinstance(value, list):
                out[key] = list(value)
            elif isinstance(value, Mapping):
                out[key] = dict(value)
            else:
                out[key] = value
        return out

    return walk(schema), texts


def schema_literals(schema: Any) -> list[Any]:
    """Every ``enum`` member and ``const`` value in a schema, as written (objects and arrays included)."""
    found: list[Any] = []

    def walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        for key, value in node.items():
            if key in _SUBSCHEMA_MAP_KEYS and isinstance(value, Mapping):
                for sub in value.values():
                    walk(sub)
            elif key in _SUBSCHEMA_KEYS and isinstance(value, Mapping):
                walk(value)
            elif key in _SUBSCHEMA_LIST_KEYS and isinstance(value, list):
                for sub in value:
                    walk(sub)
            elif key == "enum" and isinstance(value, list):
                found.extend(value)
            elif key == "const":
                found.append(value)

    walk(schema)
    return found


def schema_strings(schema: Any) -> dict[str, list[str]]:
    """Publisher-chosen strings in a schema, by origin: property names, enum/const strings, patterns.

    Used to lint third-party tool schemas, whose property names and enum members reach the model
    as part of the tool manifest just like descriptions do.
    """
    found: dict[str, list[str]] = {"property_names": [], "values": [], "patterns": []}

    def walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        for key, value in node.items():
            if key in _SUBSCHEMA_MAP_KEYS and isinstance(value, Mapping):
                for name, sub in value.items():
                    found["property_names"].append(str(name))
                    walk(sub)
            elif key in _SUBSCHEMA_KEYS and isinstance(value, Mapping):
                walk(value)
            elif key in _SUBSCHEMA_LIST_KEYS and isinstance(value, list):
                for sub in value:
                    walk(sub)
            elif key == "enum" and isinstance(value, list):
                found["values"].extend(v if isinstance(v, str) else canonical_json(v) for v in value)
            elif key == "const":
                found["values"].append(value if isinstance(value, str) else canonical_json(value))
            elif key == "pattern" and isinstance(value, str):
                found["patterns"].append(value)
            elif key == "required" and isinstance(value, list):
                found["property_names"].extend(str(v) for v in value)

    walk(schema)
    return found
