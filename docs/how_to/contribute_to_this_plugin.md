# Contribute to This Plugin

Run the relevant tests before opening a pull request against `main`.

## Simulations compatibility

The **Simulations compatibility** workflow runs the full NMR test suite against
the built wheel with three selections of `nomad-simulations`:

- The minimum release declared in `pyproject.toml`.
- The latest stable release satisfying that requirement, resolved from PyPI.
- The exact release or Git commit selected by the simulation parsers' `uv.lock`
  on `develop`, including versions between the minimum and latest releases.

It runs on pull requests, pushes to `main`, and weekly so upstream updates are
checked even when NMR does not change. Run it manually with `parser_ref` to test
a specific parser branch, tag, or commit. Job summaries record the parser
revision, selected requirement, and installed versions. The parser job tests
NMR with the parser's simulations selection; it does not install or run the
parser suite or reproduce the complete parser/distro environment.

## Release workflow

Package versions come from Git tags through `setuptools-scm`; no manual version
bump is needed. Validate NMR against the public `nomad-simulations` release
selected for the dependency cascade before releasing.

1. Ensure CI passes for the commit selected from `main`.
2. Run **Actions → Build and Publish Python Package → Run workflow** on the
   candidate branch. This checks the package without uploading it.
3. Create a GitHub release at the validated commit with an unused version tag
   such as `v0.1.8`, or `v0.1.8rc1` for a release candidate.
4. Publish the release and approve the `pypi` deployment if required. The
   workflow checks and installs the built distributions before uploading them.
5. Verify the files on [PyPI](https://pypi.org/project/nomad-nmr-schema/) and
   install the exact published version in a fresh environment.

GitHub prereleases also upload to real PyPI, so use a prerelease version in the
tag. Publishing uses the repository's `pypi` environment and
[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/).

