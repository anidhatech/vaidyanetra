"""
BIO label schema for VaidyaNetra PII/PHI entity types.

Defines the mapping between entity types and their BIO-encoded integer
IDs.  Every module in the pipeline references this schema to ensure
consistent label encoding/decoding across data loading, training,
inference, and evaluation.

Entity types
------------
* **PERSON_NAME** -- Patient, doctor, or relative names.
* **AADHAAR** -- 12-digit Indian unique identification number.
* **PAN** -- Permanent Account Number (Indian tax ID).
* **PHONE** -- Indian phone numbers (mobile + landline).
* **EMAIL** -- RFC-5322 email addresses.
* **ADDRESS** -- Indian postal addresses with PIN codes.
* **DOB** -- Dates of birth in any format.
* **HOSPITAL_ID** -- Hospital/clinic registration or MRN numbers.
* **DIAGNOSIS** -- Medical diagnoses, conditions, and diseases.
* **MEDICATION** -- Drug names, dosages, and prescriptions.
* **PROCEDURE** -- Medical procedures and surgeries.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LabelSchema:
    """
    BIO label schema for Indian medical PII/PHI entities.

    The schema uses the BIO (Begin-Inside-Outside) tagging convention:

    * ``O`` -- Token is not part of any entity.
    * ``B-<TYPE>`` -- Token is the *first* token of an entity of type
      ``<TYPE>``.
    * ``I-<TYPE>`` -- Token is a *continuation* token of an entity of
      type ``<TYPE>``.

    The integer ID assigned to each label is deterministic and derived
    from the alphabetically sorted entity-type list, ensuring stability
    across runs.

    Attributes:
        entity_types: Tuple of canonical entity-type names.
        label_list: Complete ordered list of BIO labels including ``O``.
        label_to_id: Mapping from label string to integer ID.
        id_to_label: Mapping from integer ID to label string.
        num_labels: Total number of distinct labels.
    """

    entity_types: tuple[str, ...] = (
        "AADHAAR",
        "ADDRESS",
        "DIAGNOSIS",
        "DOB",
        "EMAIL",
        "HOSPITAL_ID",
        "MEDICATION",
        "PERSON_NAME",
        "PAN",
        "PHONE",
        "PROCEDURE",
    )

    label_list: list[str] = field(init=False, repr=False)
    label_to_id: dict[str, int] = field(init=False, repr=False)
    id_to_label: dict[int, str] = field(init=False, repr=False)
    num_labels: int = field(init=False)

    def __post_init__(self) -> None:
        """Build derived label maps from entity_types."""
        labels: list[str] = ["O"]
        for etype in sorted(self.entity_types):
            labels.append(f"B-{etype}")
            labels.append(f"I-{etype}")

        l2id = {label: idx for idx, label in enumerate(labels)}
        id2l = {idx: label for idx, label in enumerate(labels)}

        # Bypass frozen dataclass restriction for computed fields
        object.__setattr__(self, "label_list", labels)
        object.__setattr__(self, "label_to_id", l2id)
        object.__setattr__(self, "id_to_label", id2l)
        object.__setattr__(self, "num_labels", len(labels))

    def encode(self, label: str) -> int:
        """
        Convert a BIO label string to its integer ID.

        Args:
            label: A BIO label string (e.g. ``"B-AADHAAR"``).

        Returns:
            The corresponding integer ID.

        Raises:
            KeyError: If *label* is not in the schema.
        """
        if label not in self.label_to_id:
            raise KeyError(
                f"Unknown label '{label}'. Valid labels: {self.label_list}"
            )
        return self.label_to_id[label]

    def decode(self, label_id: int) -> str:
        """
        Convert an integer label ID back to its BIO string.

        Args:
            label_id: An integer label ID.

        Returns:
            The corresponding BIO label string.

        Raises:
            KeyError: If *label_id* is not in the schema.
        """
        if label_id not in self.id_to_label:
            raise KeyError(
                f"Unknown label ID {label_id}. Valid IDs: 0..{self.num_labels - 1}"
            )
        return self.id_to_label[label_id]

    def get_entity_type(self, label: str) -> str | None:
        """
        Extract the entity type from a BIO label.

        Args:
            label: A BIO label string (e.g. ``"B-PHONE"``).

        Returns:
            The entity type (e.g. ``"PHONE"``), or ``None`` for ``"O"``.
        """
        if label == "O":
            return None
        parts = label.split("-", maxsplit=1)
        if len(parts) == 2:
            return parts[1]
        return None

    def is_begin(self, label: str) -> bool:
        """Return ``True`` if *label* is a B- (begin) tag."""
        return label.startswith("B-")

    def is_inside(self, label: str) -> bool:
        """Return ``True`` if *label* is an I- (inside/continuation) tag."""
        return label.startswith("I-")

    def bio_labels_for(self, entity_type: str) -> tuple[str, str]:
        """
        Return the ``(B-<TYPE>, I-<TYPE>)`` pair for an entity type.

        Args:
            entity_type: Canonical entity type name.

        Returns:
            A 2-tuple of the begin and inside labels.

        Raises:
            ValueError: If *entity_type* is not in the schema.
        """
        if entity_type not in self.entity_types:
            raise ValueError(
                f"Unknown entity type '{entity_type}'. "
                f"Valid types: {self.entity_types}"
            )
        return f"B-{entity_type}", f"I-{entity_type}"
