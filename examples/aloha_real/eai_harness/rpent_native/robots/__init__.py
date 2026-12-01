"""Namespace used when the RPent core wheel has no bundled robot packages."""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
