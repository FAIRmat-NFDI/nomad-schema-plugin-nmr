# Contribute to This Plugin

Run the relevant tests before opening a pull request against `main`.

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

