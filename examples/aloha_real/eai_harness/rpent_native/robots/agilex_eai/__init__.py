"""Lazy native RPent robot discovery entry."""


def get_robot_spec():
    from .robot_spec import get_robot_spec as factory

    return factory()


def get_toolkit(**kwargs):
    from .robot_spec import get_toolkit as factory

    return factory(**kwargs)
