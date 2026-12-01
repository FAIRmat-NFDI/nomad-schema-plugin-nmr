# Publish to PyPI

Maintainers publish **`nomad-nmr-schema`** from
**`FAIRmat-NFDI/nomad-schema-plugin-nmr`** using
`.github/workflows/publish.yml`. The repository name and PyPI project name are
different; use the values below exactly.

## Release the upstream schema first

The release order is `nomad-simulations`, then `nomad-nmr-schema`, then
`nomad-simulation-parsers`. The independent `nomad-file-parser` package also
needs a public release before the final simulation-parser upload.

The package requires `nomad-simulations>=0.10.0`. Test the NMR suite against
the selected upstream release and public NOMAD dependencies, then run the
packaging workflow. PyPI rejects Git URL requirements. A development
installation against a moving Git branch is not evidence that the public
package can be installed.

## Register the PyPI publisher

Sign in to your PyPI account with a verified email and two-factor authentication.
For the first upload, open
[account publishing settings](https://pypi.org/manage/account/publishing/),
choose the GitHub form for a pending publisher, and fill in:

| Field | Value |
| --- | --- |
| PyPI project name | `nomad-nmr-schema` |
| Owner | `FAIRmat-NFDI` |
| Repository name | `nomad-schema-plugin-nmr` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

Use the workflow filename, without `.github/workflows/`. Save the form and
check the entry appears among the pending publishers. The first successful
upload creates the PyPI project and activates the publisher; registering a
pending publisher does not reserve the project name.

If the project already exists when doing this, an existing PyPI project owner
should add the same publisher under the project's **Publishing** settings.
After the first upload, add the intended PyPI collaborators separately from
the workflow's publishing authorization.

## Configure GitHub

Create the **`pypi`** environment in **Settings → Environments**. Configure
required reviewers and release-tag restrictions according to the maintainers'
policy, for example tags matching `v*`. No PyPI token or GitHub secret is needed.
Merge the workflow and publishing guide into `main`.

The workflow builds a wheel and source distribution, checks their metadata
and README, rejects direct URL dependencies, and verifies release-tag
consistency. Each artifact is installed in its own job from public PyPI and
the NMR plugin is loaded. The upload job alone has `id-token: write`.
Dependabot checks pinned actions weekly.

## Validate and publish

1. Verify the upstream dependency requirement and run the existing NMR tests
   for the exact release commit.
2. Use **Actions → Build and Publish Python Package → Run workflow** on the
   candidate branch. A manual run checks the artifacts without uploading.
3. Create and publish a GitHub release with an unused PEP 440 version tag.
   Existing Git tags go through `v0.1.7`; `v0.1.8rc1` is one possible next
   candidate, not a selected release number. The release commit must contain
   the publishing workflow and validated dependencies.
4. Approve the `pypi` deployment if required. GitHub prereleases also upload to
   real PyPI; use a prerelease version in the tag. Drafts do not upload.
5. Verify files and provenance on the
   [PyPI project](https://pypi.org/project/nomad-nmr-schema/) and install the
   exact published version in a fresh environment.

Once this release is available, update and test the NMR dependency in the
simulation-parser repository before its final release. These workflows keep
each release independent; they do not automatically release downstream repos.

## References

- [PyPI: create a project with a pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
- [PyPI: add a publisher to an existing project](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
