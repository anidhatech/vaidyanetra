"""
Pseudonymisation engine for VaidyaNetra.

Replaces detected PII/PHI entities with realistic but synthetic
substitutes rather than opaque tokens like ``[AADHAAR]``.  This
preserves the readability and statistical properties of the text
while preventing re-identification.

The engine uses deterministic generation keyed by the original
value so that the same entity always maps to the same pseudonym
within a single document (referential consistency).  A per-request
salt prevents cross-document linkage.

Examples of pseudonymised output::

    "Dr. Rajesh Kumar"     → "Dr. Anil Sharma"
    "2345 6789 0123"       → "3456 7890 1234"
    "ABCPD1234E"           → "EFGPH5678K"
    "rajesh@hospital.org"  → "anil.s@clinic.in"
    "+91 98765 43210"      → "+91 87654 32109"
    "15-03-1985"           → "22-07-1978"
"""

from __future__ import annotations

import hashlib
import logging
import random
import string
from dataclasses import dataclass, field
from typing import Optional

from vaidyanetra.services.anonymiser.services.ner_engine import DetectedEntity

logger = logging.getLogger(__name__)


# ── Pseudonym lookup tables ──────────────────────────────────────────

_INDIAN_FIRST_NAMES: list[str] = [
    "Anil", "Priya", "Suresh", "Kavita", "Ramesh", "Anita",
    "Vikram", "Sunita", "Manoj", "Deepa", "Sanjay", "Rekha",
    "Rajiv", "Meena", "Amit", "Pooja", "Nitin", "Savita",
    "Arvind", "Neha", "Prakash", "Geeta", "Mohan", "Lata",
    "Dinesh", "Usha", "Sunil", "Asha", "Vinod", "Seema",
]

_INDIAN_LAST_NAMES: list[str] = [
    "Sharma", "Patel", "Singh", "Gupta", "Verma", "Rao",
    "Reddy", "Mehta", "Joshi", "Iyer", "Nair", "Pillai",
    "Das", "Mukherjee", "Chatterjee", "Mishra", "Pandey",
    "Kulkarni", "Deshmukh", "Bhatt", "Shah", "Thakur",
    "Bose", "Sinha", "Chopra", "Malhotra", "Kapoor", "Saxena",
]

_STREETS: list[str] = [
    "MG Road", "Station Road", "Gandhi Nagar", "Nehru Colony",
    "Park Street", "Civil Lines", "Rajaji Nagar", "Lal Bagh Road",
    "Temple Street", "Market Road", "Lake View Colony", "Green Park",
]

_CITIES: list[str] = [
    "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad",
    "Pune", "Ahmedabad", "Kolkata", "Jaipur", "Lucknow",
    "Chandigarh", "Bhopal", "Kochi", "Coimbatore", "Nagpur",
]

_DIAGNOSES: list[str] = [
    "Type 2 Diabetes Mellitus", "Essential Hypertension",
    "Chronic Kidney Disease Stage 3", "Iron Deficiency Anaemia",
    "Acute Bronchitis", "Osteoarthritis", "Hypothyroidism",
    "Migraine without Aura", "Gastroesophageal Reflux Disease",
    "Urinary Tract Infection", "Chronic Obstructive Pulmonary Disease",
]

_MEDICATIONS: list[str] = [
    "Metformin 500mg", "Amlodipine 5mg", "Atorvastatin 10mg",
    "Omeprazole 20mg", "Losartan 50mg", "Aspirin 75mg",
    "Paracetamol 500mg", "Ibuprofen 400mg", "Azithromycin 500mg",
    "Levothyroxine 50mcg", "Clopidogrel 75mg", "Glimepiride 2mg",
]

_PROCEDURES: list[str] = [
    "Complete Blood Count", "Chest X-Ray PA View",
    "Electrocardiogram", "Lipid Profile", "Renal Function Test",
    "Ultrasonography Abdomen", "CT Scan Brain Plain",
    "Echocardiography", "Thyroid Function Test",
    "Upper GI Endoscopy", "MRI Lumbar Spine", "HbA1c Test",
]

_EMAIL_DOMAINS: list[str] = [
    "clinic.in", "hospital.org", "medcare.co.in",
    "health.net", "care.in", "medplus.org",
]


# ── Deterministic RNG seeding ───────────────────────────────────────


def _seeded_rng(original: str, salt: str) -> random.Random:
    """
    Create a deterministic RNG from the original value and a salt.

    The same ``(original, salt)`` pair always produces the same
    sequence of pseudo-random numbers, giving referential consistency
    within a document while preventing cross-document linkage.

    Args:
        original: The original entity text.
        salt: Per-request salt string.

    Returns:
        A seeded :class:`random.Random` instance.
    """
    seed_material = f"{salt}:{original}".encode("utf-8")
    seed_int = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
    return random.Random(seed_int)


# ── Per-type pseudonym generators ────────────────────────────────────


def _pseudo_name(original: str, rng: random.Random) -> str:
    """Generate a realistic Indian name pseudonym."""
    first = rng.choice(_INDIAN_FIRST_NAMES)
    last = rng.choice(_INDIAN_LAST_NAMES)
    # Preserve honorific prefix if present
    prefixes = ("Mr.", "Mrs.", "Ms.", "Dr.", "Shri", "Smt.", "Prof.", "Master")
    for prefix in prefixes:
        if original.startswith(prefix):
            return f"{prefix} {first} {last}"
    return f"{first} {last}"


def _pseudo_aadhaar(original: str, rng: random.Random) -> str:
    """Generate a syntactically valid Aadhaar-like number."""
    first_digit = rng.randint(2, 9)
    rest = "".join(str(rng.randint(0, 9)) for _ in range(11))
    digits = str(first_digit) + rest
    # Detect original formatting (spaces, hyphens, or contiguous)
    if " " in original:
        return f"{digits[:4]} {digits[4:8]} {digits[8:]}"
    if "-" in original:
        return f"{digits[:4]}-{digits[4:8]}-{digits[8:]}"
    return digits


def _pseudo_pan(original: str, rng: random.Random) -> str:
    """Generate a syntactically valid PAN-like number."""
    first_3 = "".join(rng.choices(string.ascii_uppercase, k=3))
    fourth = rng.choice("ABCFGHLJPT")
    fifth = rng.choice(string.ascii_uppercase)
    digits = "".join(str(rng.randint(0, 9)) for _ in range(4))
    last = rng.choice(string.ascii_uppercase)
    return f"{first_3}{fourth}{fifth}{digits}{last}"


def _pseudo_phone(original: str, rng: random.Random) -> str:
    """Generate a realistic Indian phone number."""
    first = rng.choice([6, 7, 8, 9])
    rest = "".join(str(rng.randint(0, 9)) for _ in range(9))
    number = f"{first}{rest}"
    if original.startswith("+91"):
        sep = " " if " " in original[:5] else "-" if "-" in original[:5] else ""
        return f"+91{sep}{number[:5]}{sep}{number[5:]}"
    if original.startswith("0"):
        return f"0{number}"
    if " " in original:
        return f"{number[:5]} {number[5:]}"
    return number


def _pseudo_email(original: str, rng: random.Random) -> str:
    """Generate a realistic email pseudonym."""
    first = rng.choice(_INDIAN_FIRST_NAMES).lower()
    last_initial = rng.choice(_INDIAN_LAST_NAMES)[0].lower()
    domain = rng.choice(_EMAIL_DOMAINS)
    return f"{first}.{last_initial}@{domain}"


def _pseudo_dob(original: str, rng: random.Random) -> str:
    """Generate a random date in the same format as the original."""
    day = rng.randint(1, 28)
    month = rng.randint(1, 12)
    year = rng.randint(1950, 2005)

    # Detect separator
    if "/" in original:
        return f"{day:02d}/{month:02d}/{year}"
    if "." in original:
        return f"{day:02d}.{month:02d}.{year}"
    if any(m in original for m in ("January", "Jan")):
        months = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        return f"{day} {months[month - 1]} {year}"
    return f"{day:02d}-{month:02d}-{year}"


def _pseudo_address(original: str, rng: random.Random) -> str:
    """Generate a synthetic Indian address."""
    house_num = rng.randint(1, 999)
    street = rng.choice(_STREETS)
    city = rng.choice(_CITIES)
    pin = rng.randint(100000, 999999)
    return f"H.No. {house_num}, {street}, {city} - {pin}"


def _pseudo_hospital_id(original: str, rng: random.Random) -> str:
    """Generate a synthetic hospital/MRN ID."""
    prefix = rng.choice(["MRN", "HID", "PAT", "REG"])
    number = "".join(str(rng.randint(0, 9)) for _ in range(8))
    return f"{prefix}-{number}"


def _pseudo_diagnosis(original: str, rng: random.Random) -> str:
    """Replace with a random diagnosis."""
    return rng.choice(_DIAGNOSES)


def _pseudo_medication(original: str, rng: random.Random) -> str:
    """Replace with a random medication."""
    return rng.choice(_MEDICATIONS)


def _pseudo_procedure(original: str, rng: random.Random) -> str:
    """Replace with a random procedure."""
    return rng.choice(_PROCEDURES)


# ── Generator dispatch ──────────────────────────────────────────────

_GENERATORS: dict[str, callable] = {
    "NAME": _pseudo_name,
    "AADHAAR": _pseudo_aadhaar,
    "PAN": _pseudo_pan,
    "PHONE": _pseudo_phone,
    "EMAIL": _pseudo_email,
    "DOB": _pseudo_dob,
    "ADDRESS": _pseudo_address,
    "HOSPITAL_ID": _pseudo_hospital_id,
    "DIAGNOSIS": _pseudo_diagnosis,
    "MEDICATION": _pseudo_medication,
    "PROCEDURE": _pseudo_procedure,
}


# ── Pseudonymisation result ─────────────────────────────────────────


@dataclass
class PseudonymMapping:
    """
    Mapping from an original entity to its pseudonym.

    Attributes:
        entity_type: Canonical entity type.
        original: The original sensitive text.
        pseudonym: The generated replacement.
        start: Start character offset in the original text.
        end: End character offset in the original text.
    """

    entity_type: str
    original: str
    pseudonym: str
    start: int
    end: int


@dataclass
class PseudonymisationResult:
    """
    Result of pseudonymising a text.

    Attributes:
        pseudonymised_text: Text with entities replaced by pseudonyms.
        mappings: List of original → pseudonym mappings.
    """

    pseudonymised_text: str
    mappings: list[PseudonymMapping] = field(default_factory=list)


# ── Public API ──────────────────────────────────────────────────────


def generate_pseudonym(
    entity_type: str,
    original_text: str,
    salt: str,
) -> str:
    """
    Generate a pseudonym for a single entity.

    Args:
        entity_type: The canonical entity type name.
        original_text: The original sensitive text.
        salt: Per-request salt for deterministic generation.

    Returns:
        A synthetic replacement string.
    """
    generator = _GENERATORS.get(entity_type)
    if generator is None:
        # Fallback: generic bracket token
        return f"[{entity_type}]"

    rng = _seeded_rng(original_text, salt)
    return generator(original_text, rng)


def pseudonymise_entities(
    text: str,
    entities: list[DetectedEntity],
    salt: str,
) -> PseudonymisationResult:
    """
    Replace detected entities with pseudonyms.

    Entities are replaced from right to left to preserve character
    offsets.  The same original text always maps to the same pseudonym
    within a single request (determined by the salt), giving
    referential consistency.

    Args:
        text: The original input text.
        entities: Detected entities sorted by start position.
        salt: Per-request salt for deterministic pseudonym generation.

    Returns:
        A :class:`PseudonymisationResult` with the pseudonymised text
        and all mappings.
    """
    # Sort by start position for stable processing
    sorted_entities = sorted(entities, key=lambda e: e.start)

    # Build a cache so the same original text always gets the same
    # pseudonym (referential consistency)
    pseudo_cache: dict[tuple[str, str], str] = {}
    mappings: list[PseudonymMapping] = []
    output = text

    # Replace from right to left
    for entity in reversed(sorted_entities):
        cache_key = (entity.entity_type, entity.text)
        if cache_key not in pseudo_cache:
            pseudo_cache[cache_key] = generate_pseudonym(
                entity.entity_type, entity.text, salt,
            )

        pseudonym = pseudo_cache[cache_key]
        output = output[:entity.start] + pseudonym + output[entity.end:]

        mappings.append(PseudonymMapping(
            entity_type=entity.entity_type,
            original=entity.text,
            pseudonym=pseudonym,
            start=entity.start,
            end=entity.end,
        ))

    # Restore original order
    mappings.reverse()

    return PseudonymisationResult(
        pseudonymised_text=output,
        mappings=mappings,
    )
