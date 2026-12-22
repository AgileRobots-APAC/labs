"""Name-to-index resolution of a contract's element names against a message's published names."""

from collections.abc import Sequence


class ElementNameMismatchError(ValueError):
    """Raised when element names are absent from, or ambiguous in, the published names."""

    def __init__(self, missing: Sequence[str], ambiguous: Sequence[str], published_names: Sequence[str]) -> None:
        """Keep the mismatched names so each caller can word the error in its own context."""
        self.missing = tuple(missing)
        self.ambiguous = tuple(ambiguous)
        problems = [f"missing {', '.join(self.missing)}"] if self.missing else []
        problems += [f"ambiguous {', '.join(self.ambiguous)}"] if self.ambiguous else []
        super().__init__(f"{'; '.join(problems)} (published: {', '.join(published_names)})")


def resolve_element_indices(element_names: Sequence[str], published_names: Sequence[str]) -> list[int]:
    """Return the published index of each element name, matched exactly or after a ``<prefix>_``.

    Raises:
        ElementNameMismatchError: If an element matches no published name, or more than one.
    """
    # Publishers may prefix contract names with an underscore-delimited robot namespace
    matches_by_name = {
        name: [
            index
            for index, published in enumerate(published_names)
            if published == name or published.endswith(f"_{name}")
        ]
        for name in element_names
    }
    missing = [name for name, matches in matches_by_name.items() if not matches]
    ambiguous = [name for name, matches in matches_by_name.items() if len(matches) > 1]
    if missing or ambiguous:
        raise ElementNameMismatchError(missing, ambiguous, published_names)
    return [matches_by_name[name][0] for name in element_names]
