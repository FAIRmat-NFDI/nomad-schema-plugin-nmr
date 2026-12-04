"""Select simulations requirements for the NMR compatibility CI jobs."""

import argparse
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version


def simulations_requirement(project: dict) -> Requirement:
    requirements = [Requirement(value) for value in project['project']['dependencies']]
    matches = [
        requirement
        for requirement in requirements
        if canonicalize_name(requirement.name) == 'nomad-simulations'
    ]
    if len(matches) != 1 or matches[0].url or matches[0].marker:
        raise ValueError('Declare one unconditional simulations release requirement.')
    return matches[0]


def minimum_requirement(requirement: Requirement) -> str:
    lower_bounds = [
        Version(specifier.version)
        for specifier in requirement.specifier
        if specifier.operator in ('>=', '==', '~=')
        and not specifier.version.endswith('.*')
    ]
    if not lower_bounds:
        raise ValueError('The simulations requirement needs an inclusive minimum.')
    minimum = max(lower_bounds)
    if not requirement.specifier.contains(minimum, prereleases=True):
        raise ValueError('The declared minimum is excluded by another constraint.')
    return f'nomad-simulations=={minimum}'


def parser_requirement(requirement: Requirement, lock: dict) -> str:
    matches = [
        package
        for package in lock['package']
        if canonicalize_name(package['name']) == 'nomad-simulations'
    ]
    if len(matches) != 1:
        raise ValueError('Expected exactly one simulations entry in the parser lock.')
    package = matches[0]
    version = Version(package['version'])
    if not requirement.specifier.contains(version, prereleases=True):
        raise ValueError(
            f'Parser-locked simulations {version} is outside {requirement}.'
        )
    source = package['source']
    if 'git' in source:
        url = urlsplit(source['git'])
        if not re.fullmatch(r'[0-9a-f]{40}', url.fragment):
            raise ValueError('The parser lock must contain a full Git commit SHA.')
        repository = urlunsplit((url.scheme, url.netloc, url.path, '', ''))
        return f'nomad-simulations @ git+{repository}@{url.fragment}'
    if 'registry' in source:
        return f'nomad-simulations=={version}'
    raise ValueError('The parser lock must select a registry release or Git commit.')


def main() -> None:
    import tomllib  # CI uses Python 3.12; helper functions also work on Python 3.10.

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=('minimum', 'latest', 'parser-lock'))
    parser.add_argument('--pyproject', type=Path, default=Path('pyproject.toml'))
    parser.add_argument('--parser-lock', type=Path)
    args = parser.parse_args()
    requirement = simulations_requirement(tomllib.loads(args.pyproject.read_text()))
    if args.target == 'minimum':
        selected = minimum_requirement(requirement)
    elif args.target == 'latest':
        selected = str(requirement)
    else:
        if args.parser_lock is None:
            parser.error('--parser-lock is required for the parser-lock target')
        selected = parser_requirement(
            requirement, tomllib.loads(args.parser_lock.read_text())
        )
    print(selected)


if __name__ == '__main__':
    main()
