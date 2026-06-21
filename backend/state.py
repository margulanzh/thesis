"""
Shared in-memory state between requests.
Simple module-level cache — suitable for single-user dissertation prototype.
"""

# Populated when POST /api/forecast is called.
# Re-used by POST /api/reserve for seasonal risk assessment.
level1_csv_cache: dict = {"bytes": None}
