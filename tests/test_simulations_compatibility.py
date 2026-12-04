"""Guard the release and exact-commit selection used by compatibility CI."""

import importlib.util
from pathlib import Path

import pytest
from packaging.requirements import Requirement

script = Path(__file__).parents[1] / '.github/scripts/simulations_compatibility.py'
spec = importlib.util.spec_from_file_location('simulations_compatibility', script)
compatibility = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compatibility)


@pytest.mark.parametrize('constraint', ['>=0.10.0', '>=0.10.0,<0.12', '~=0.10.0'])
def test_minimum_comes_from_declared_requirement(constraint):
    requirement = Requirement(f'nomad-simulations{constraint}')
    assert compatibility.minimum_requirement(requirement) == 'nomad-simulations==0.10.0'


@pytest.mark.parametrize('constraint', ['<0.12', '>0.10.0', '>=0.10.0,!=0.10.0'])
def test_invalid_minimum_is_reported(constraint):
    with pytest.raises(ValueError):
        compatibility.minimum_requirement(Requirement(f'nomad-simulations{constraint}'))


@pytest.mark.parametrize(
    'dependency',
    [
        'nomad-simulations @ git+https://github.com/example/schema.git@develop',
        'nomad-simulations>=0.10.0; python_version>="3.12"',
    ],
)
def test_dependency_must_use_unconditional_release_constraints(dependency):
    with pytest.raises(ValueError):
        compatibility.simulations_requirement(
            {'project': {'dependencies': [dependency]}}
        )


def test_parser_can_lock_a_release_between_minimum_and_latest():
    lock = {
        'package': [
            {
                'name': 'nomad-simulations',
                'version': '0.11.0',
                'source': {'registry': 'https://pypi.org/simple'},
            },
        ]
    }
    assert (
        compatibility.parser_requirement(
            Requirement('nomad-simulations>=0.10.0,<0.13'), lock
        )
        == 'nomad-simulations==0.11.0'
    )


def test_parser_git_lock_uses_commit_instead_of_branch_or_version_label():
    commit = 'a' * 40
    repository = 'https://github.com/FAIRmat-NFDI/nomad-simulations.git'
    lock = {
        'package': [
            {
                'name': 'nomad-simulations',
                'version': '0.10.1.dev16+gaaaaaaa',
                'source': {'git': f'{repository}?rev=develop#{commit}'},
            },
        ]
    }
    assert (
        compatibility.parser_requirement(Requirement('nomad-simulations>=0.10.0'), lock)
        == f'nomad-simulations @ git+{repository}@{commit}'
    )


def test_incompatible_parser_lock_fails_without_overriding_nmr_requirement():
    lock = {
        'package': [
            {
                'name': 'nomad-simulations',
                'version': '0.9.0',
                'source': {'registry': 'https://pypi.org/simple'},
            },
        ]
    }
    with pytest.raises(ValueError, match='outside'):
        compatibility.parser_requirement(Requirement('nomad-simulations>=0.10.0'), lock)


def test_parser_git_lock_requires_an_immutable_commit():
    lock = {
        'package': [
            {
                'name': 'nomad-simulations',
                'version': '0.10.0',
                'source': {'git': 'https://github.com/example/schema.git?rev=develop'},
            },
        ]
    }
    with pytest.raises(ValueError, match='full Git commit'):
        compatibility.parser_requirement(Requirement('nomad-simulations>=0.10.0'), lock)


def test_ambiguous_parser_lock_is_reported():
    package = {
        'name': 'nomad-simulations',
        'version': '0.10.0',
        'source': {'registry': 'https://pypi.org/simple'},
    }
    with pytest.raises(ValueError, match='exactly one'):
        compatibility.parser_requirement(
            Requirement('nomad-simulations>=0.10.0'), {'package': [package, package]}
        )
