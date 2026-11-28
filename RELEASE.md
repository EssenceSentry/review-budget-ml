# Releases

Versions come from git tags. Between tags, builds are development versions
such as `1.2.1.dev3+g<sha>`.

To release:

1. Make sure CI passes on `main`.
2. Tag the commit and push the tag:

   ```bash
   git tag v1.2.0
   git push origin v1.2.0
   ```

3. The release workflow builds the distributions and publishes them to PyPI
   through trusted publishing, so no API token is stored anywhere.

Before the first release, add a trusted publisher on PyPI for this repository,
the workflow `release.yml` and the environment `pypi`, and create that
environment under the repository's Settings › Environments.
