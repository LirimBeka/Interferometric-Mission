"""First test: the package can be imported and has a version number."""

import interferometry


def test_package_imports():
    assert interferometry is not None


def test_package_has_version():
    assert isinstance(interferometry.__version__, str)
    assert interferometry.__version__.count(".") == 2  # format X.Y.Z
