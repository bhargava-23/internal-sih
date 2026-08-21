"""
Contracts — canonical, provider-neutral data models.

This package contains pure Pydantic dataclass-like models that define
the canonical request/response shapes shared between:

  - the adapter layer (providers like Open-Meteo)
  - the domain layer (Layer 1, Layer 2, physics forecast)
  - the API layer (FastAPI routes)

Rules:
  - No provider-specific field names in this package.
  - No FastAPI route objects imported here.
  - No SQLAlchemy models imported here.
  - No Layer 1 / Layer 2 business logic here.

Source of truth:
  docs/03_TRD.docx §adapters / §API
  docs/04_BACKEND_SCHEMA.docx §6 (canonical API contracts)
"""
