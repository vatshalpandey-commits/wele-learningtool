"""WeLe backend: one Python 3.12 project shared by the API and the worker."""

__version__ = "0.1.0"

# The pipeline release stamped on every artifact and vector record (VECTOR_RECORD_SCHEMA).
# Raise it whenever a stage's output format or behaviour changes.
PIPELINE_VERSION = "1.0.0"
