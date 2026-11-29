"""ASGI entrypoint. Importing this module trains a missing model."""

from healthtrack.main import create_app

app = create_app()
