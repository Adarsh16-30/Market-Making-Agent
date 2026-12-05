import logging

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup(level: str | int) -> None:
    """One logging setup for the CLI and for every worker process (spawned workers start unconfigured)."""
    logging.basicConfig(level=level, format=FORMAT)
