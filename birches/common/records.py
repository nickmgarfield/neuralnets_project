"""Converts dataclasses to and from the nested dictionaries of TOML and JSON.

from_dict() checks every value against the type hints of the dataclass, and its error messages name the attribute that
is wrong. An attribute may be a number, text, an enum member (written in lowercase), another dataclass, a tuple of
these, or a dictionary with text keys.

None means unknown. find_unknowns() lists the unknown attributes, and fill_unknowns() fills them in.
"""

import dataclasses
import enum
import types
import typing

if typing.TYPE_CHECKING:
    from _typeshed import DataclassInstance

# Type hint for a number that may be below zero. from_dict() rejects negative values for every other number.
Signed = typing.Annotated[float, "may be negative"]
# Any dataclass.
Record = typing.TypeVar("Record", bound="DataclassInstance")


def _get_hints(cls: type) -> dict[str, typing.Any]:
    return typing.get_type_hints(cls, include_extras=True)


def _list_choices(hint: typing.Any) -> dict[str, typing.Any]:
    """Lists the dataclasses that an attribute can hold, by name. Empty unless there are several to choose from."""
    options = typing.get_args(hint) if typing.get_origin(hint) in (types.UnionType, typing.Union) else ()
    classes = [option for option in options if isinstance(option, type) and dataclasses.is_dataclass(option)]
    return {option.__name__: option for option in classes}


def find_unknowns(part: typing.Any) -> list[str]:
    """Lists the attributes that are None.

    Args:
        part (object): A dataclass. Nested dataclasses are searched too, but tuples are not.

    Returns:
        list[str]: Path of each attribute, such as "attic.insulation_r".
    """
    found = []
    for field in dataclasses.fields(part):
        value = getattr(part, field.name)
        if value is None:
            found.append(field.name)
        elif dataclasses.is_dataclass(value) and not _list_choices(_get_hints(type(part))[field.name]):
            found += [f"{field.name}.{path}" for path in find_unknowns(value)]
    return found


def fill_unknowns(known: Record, guess: Record) -> Record:
    """Replaces the attributes that are None with those of another object.

    Args:
        known (object): A dataclass.
        guess (object): An object of the same class to take the values from.

    Returns:
        object: The filled copy. Tuples are never merged: each comes entirely from one of the two objects.
    """
    changes = {}
    for field in dataclasses.fields(known):
        mine, theirs = getattr(known, field.name), getattr(guess, field.name)
        if mine is None:
            changes[field.name] = theirs
        elif (
            dataclasses.is_dataclass(mine)
            and not isinstance(mine, type)
            and not _list_choices(_get_hints(type(known))[field.name])
        ):
            changes[field.name] = fill_unknowns(mine, theirs)
    return dataclasses.replace(known, **changes)


def to_dict(value: object) -> typing.Any:
    """Converts a dataclass to nested dictionaries, leaving out attributes that are None or at their default.

    Args:
        value (object): A dataclass, or any value one can hold.

    Returns:
        object: A dictionary for a dataclass, a list for a tuple, and a lowercase name for an enum member. Other values
        are returned as they are.
    """
    if dataclasses.is_dataclass(value):
        values = {}
        for field in dataclasses.fields(value):
            item = getattr(value, field.name)
            if item is not None and item != field.default:
                values[field.name] = to_dict(item)
                if _list_choices(_get_hints(type(value))[field.name]):
                    values[field.name] = {"type": type(item).__name__} | values[field.name]
        return values
    if isinstance(value, enum.Enum):
        return value.name.lower()
    if isinstance(value, dict):
        return {name: to_dict(item) for name, item in value.items()}
    return [to_dict(item) for item in value] if isinstance(value, tuple) else value


def from_dict(cls: type[Record], values: object, path: str) -> Record:
    """Creates a dataclass from a dictionary.

    Args:
        cls (type): The dataclass.
        values (dict): Its attributes, as read from TOML or JSON.
        path (str): Name of the object in error messages, such as "building".

    Returns:
        object: An instance of the class.

    Raises:
        ValueError: An attribute has an unknown name, is missing, or has an invalid value.
    """
    if not isinstance(values, dict):
        raise ValueError(f"{path} must be a table of attributes.")
    hints = _get_hints(cls)
    if extra := set(values) - set(hints):
        raise ValueError(f"{path} has no attribute {', '.join(sorted(map(str, extra)))}. It has {', '.join(hints)}.")
    parsed = {name: _parse(hints[name], value, f"{path}.{name}") for name, value in values.items()}
    try:
        return cls(**parsed)
    except TypeError as error:
        raise ValueError(f"{path} lacks an attribute: {error}") from error
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def _parse(hint: typing.Any, value: typing.Any, path: str) -> typing.Any:
    """Converts a value to the type of its attribute."""
    options = typing.get_args(hint) if typing.get_origin(hint) in (types.UnionType, typing.Union) else (hint,)
    if value is None and type(None) in options:
        return None
    if choices := _list_choices(hint):
        names = ", ".join(choices)
        if not isinstance(value, dict) or value.get("type") not in choices:
            raise ValueError(f"{path} must be a table with a type, which is one of {names}.")
        return from_dict(choices[value["type"]], {key: item for key, item in value.items() if key != "type"}, path)
    for option in options:
        if isinstance(option, type) and dataclasses.is_dataclass(option):
            return from_dict(option, value, path)
        if typing.get_origin(option) is tuple:
            if not isinstance(value, list):
                raise ValueError(f"{path} must be a list.")
            return tuple(_parse(typing.get_args(option)[0], item, f"{path}[{i}]") for i, item in enumerate(value))
        if typing.get_origin(option) is dict:
            if not isinstance(value, dict):
                raise ValueError(f"{path} must be a table.")
            return {key: _parse(typing.get_args(option)[1], item, f"{path}.{key}") for key, item in value.items()}
        if isinstance(option, enum.EnumType) and isinstance(value, str):
            if value.upper() not in option.__members__:
                raise ValueError(f"{path} must be one of {', '.join(name.lower() for name in option.__members__)}.")
            return option[value.upper()]
        if option is bool and isinstance(value, bool) or option is str and isinstance(value, str):
            return value
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        # NaN fails too.
        if is_number and option in (int, float, Signed) and (0 <= value < 1e6 or option is Signed and abs(value) < 1e6):
            if option is int and value != int(value):
                continue
            return int(value) if option is int else float(value)
    raise ValueError(f"{path} cannot be {value!r}.")
