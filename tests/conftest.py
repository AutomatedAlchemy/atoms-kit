"""Start the shared builds of test_atoms_kit_runs.py when collection ends, and only when
a selected test uses the `shared` fixture: then they run while the in-process core and
main tests run. `-k` that selects none of them, or --collect-only, starts nothing."""


def first_shared_item(items):
    """The first item that uses the `shared` fixture, or None."""
    for item in items:
        if "shared" in getattr(item, "fixturenames", ()):
            return item
    return None


def pytest_collection_finish(session):
    if session.config.option.collectonly:
        return
    item = first_shared_item(session.items)
    if item is not None:
        item.module.start_shared()
