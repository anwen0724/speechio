"""Whitespace and required text rules shared by synthesis and cloning."""

from ..errors import InputError


def normalize(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise InputError(f"Expected non-empty {field} without null characters")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise InputError(f"Invalid Unicode in {field}") from None
    return " ".join(value.split())
