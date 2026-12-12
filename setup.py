"""Build the optional C extension; everything else is configured in pyproject.toml.

``pefforza._csolver`` is the exact solver's search core in C. It is optional:
where it cannot be compiled (no C compiler), the package installs without it
and the solver runs in pure Python, only slower. Release wheels always
include it (see .github/workflows/release.yml).
"""

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "pefforza._csolver",
            sources=["pefforza/_csolver.c"],
            optional=True,
        )
    ]
)
