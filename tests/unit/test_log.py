import logging

from mm.log import FORMAT, setup


def test_setup_sets_level_and_format():
    root = logging.getLogger()
    saved_level, saved_handlers = root.level, root.handlers[:]
    try:
        root.handlers.clear()
        setup("WARNING")
        assert root.level == logging.WARNING
        assert root.handlers[0].formatter._fmt == FORMAT  # type: ignore[union-attr]
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
