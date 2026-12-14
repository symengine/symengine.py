# Maintaining symengine.py

These notes are for symengine.py maintainers, and for AI coding agents working
on their behalf. They describe how a release is made.

## Making a release

Releases are tagged from `main` on `symengine/symengine.py` (remote `upstream`
in a typical checkout; `origin` is the maintainer's fork). Version numbers
follow `MAJOR.MINOR.PATCH` and tags are named `vX.Y.Z`. The package version
is not stored in the source: `setuptools_scm` reads it from the git tag.

A symengine.py release normally follows a release of the SymEngine C++
library (see `RELEASE.md` in `symengine/symengine`), and shares its
`MAJOR.MINOR` version.

### 1. Update AUTHORS

There is no `bin/update_authors.sh` in this repository; run the one from a
`symengine/symengine` checkout, from the root of this repository:

```bash
../symengine/bin/update_authors.sh
git diff AUTHORS
```

The script rebuilds `AUTHORS` from `git log` (keeping the 5-line header), so
new contributors are appended in order of their first commit.

- If a contributor shows up more than once (different emails, or a GitHub
  username instead of a real name), add a `.mailmap` entry mapping it to the
  canonical `Name <email>` and re-run the script.
- Commit message: `Add <first names> to AUTHORS. Welcome to symengine.py!`
- Open a PR titled `Add <first names> to AUTHORS` with this body (see #545):

  ```markdown
  Adds the new contributors since the last update to `AUTHORS`.

  Welcome to symengine.py, and thank you for your contributions! @user1 @user2

  Here's how each of you will be listed. Please let us know if you'd like your name or email changed:

  | GitHub | AUTHORS entry |
  |---|---|
  | @user1 | Full Name <email> |
  ```

  If `.mailmap` was changed, say so in the first sentence. For contributors
  whose full name couldn't be found, add a line asking whether they would
  like to be listed by name. Find GitHub logins from the PRs they authored
  (`gh pr view <n> -R symengine/symengine.py --json author`).

### 2. Move to the SymEngine C++ release

Open a PR that points symengine.py at the C++ release (see #544, #546):

- `symengine_version.txt`: the C++ tag, e.g. `vX.Y.Z` (CI checks out
  whatever this file contains; between releases it holds a commit hash).
- `CMakeLists.txt`: `find_package(SymEngine X.Y.Z REQUIRED CONFIG ...)`.
- `README.md`: `SymEngine   >= X.Y.Z` in the prerequisites list.

Commit and PR title: `Update symengine to vX.Y.Z`.

### 3. Test the wheels

Before tagging, open a PR to `symengine/symengine-wheels` (default branch
`conda`) that builds the commit of `main` to be tagged, so the wheel builds
on all platforms are tested (see symengine/symengine-wheels#26). In
`recipe/meta.yaml`:

- Python source: `https://github.com/symengine/symengine.py/archive/<commit>.tar.gz`
  with its `sha256`. The archive has no git metadata, so add
  `SETUPTOOLS_SCM_PRETEND_VERSION={{ version }}` to `build.script_env` and
  use a `X.Y.Z.dev0` version.
- C++ source: the `symengine-X.Y.Z.tar.gz` asset of the C++ GitHub release,
  with its `sha256`.
- Drop any patches that are already in `main`.

Fix any failures in symengine.py before tagging. This PR is switched to the
release sdist in step 7.

### 4. Tag

After the AUTHORS and version PRs are merged and CI on `main` and in the
symengine-wheels PR is green, tag the tip of `main`. Tags are lightweight
(not annotated):

```bash
git fetch upstream
git tag vX.Y.Z upstream/main
git push upstream vX.Y.Z
```

### 5. Source distribution

Build the sdist from the tag:

```bash
git checkout vX.Y.Z
git clean -dfx
python -m build --sdist
```

This gives `dist/symengine-X.Y.Z.tar.gz`. Check that its version is `X.Y.Z`
(not a `.devN` version, which means the checkout is not exactly at the tag)
and that it contains `PKG-INFO` and `symengine/_version.py`. Unlike the C++
release, a `git archive` of the tag is not a valid sdist.

The same file goes to the GitHub release as `symengine.py-X.Y.Z.tar.gz`, and
to the symengine-wheels release and PyPI as `symengine-X.Y.Z.tar.gz`.

### 6. GitHub release

Create a release named `symengine.py vX.Y.Z` on the tag and upload the sdist:

```bash
cp dist/symengine-X.Y.Z.tar.gz symengine.py-X.Y.Z.tar.gz
gh release create vX.Y.Z symengine.py-X.Y.Z.tar.gz -R symengine/symengine.py \
    --title "symengine.py vX.Y.Z" --notes-file notes.md
```

Release notes follow this layout (see the v0.15.0 release):

```markdown
## What's Changed
* <PR title> by @author in https://github.com/symengine/symengine.py/pull/NNN
* ...

**Full Changelog**: https://github.com/symengine/symengine.py/compare/vPREV...vX.Y.Z
```

List the merged PRs since the previous tag
(`git log --merges --format=%s vPREV..vX.Y.Z`). Leave out CI-only and
AUTHORS PRs. Use the latest tag as `vPREV`, including patch releases that
were not uploaded to PyPI.

### 7. Wheels

Update the symengine-wheels PR from step 3 to build the release:

- `version`: `X.Y.Z`.
- Python source:
  `https://github.com/symengine/symengine.py/releases/download/vX.Y.Z/symengine.py-X.Y.Z.tar.gz`
  with its `sha256`.
- Remove `SETUPTOOLS_SCM_PRETEND_VERSION` from `build.script_env`.

Retitle the PR `Update to X.Y.Z` and merge it once CI is green. Then tag
the merge commit in `symengine/symengine-wheels` as `vX.Y.Z`:

```bash
git tag vX.Y.Z upstream/conda
git push upstream vX.Y.Z
```

CI on the tag uploads every wheel to the symengine-wheels GitHub release for
`vX.Y.Z` (title `symengine.py vX.Y.Z`; create it if the upload does not).
Also upload the sdist from step 5 to that release as `symengine-X.Y.Z.tar.gz`:

```bash
gh release upload vX.Y.Z dist/symengine-X.Y.Z.tar.gz -R symengine/symengine-wheels
```

Check that all wheels are there before going on: macOS x86_64/arm64,
manylinux x86_64/aarch64/ppc64le and Windows, for each Python ABI built
(`cp311-abi3`, `cp313-cp313t` and `cp314-cp314t` for v0.15.0).

### 8. PyPI

In a `symengine/symengine-wheels` checkout, download the wheels and the
sdist from the symengine-wheels release into `dist/`, then upload them:

```bash
./down_them_all.sh X.Y.Z
twine upload dist/symengine-X.Y.Z*
```

`down_them_all.sh` lists the ABIs and platforms it downloads. Update it to
match what should go to PyPI. For v0.15.0 that was `cp311-abi3` and
`cp314-cp314t` on all six platforms (the `cp313-cp313t` wheels were not
uploaded).

### 9. conda-forge

The conda-forge bot opens version-bump PRs on
`conda-forge/symengine-feedstock` (C++) and
`conda-forge/python-symengine-feedstock` after the releases. Check that
they pick up new minimum dependency versions, and merge the C++ one first.

### Notes

- `bin/trigger_feedstock.sh` is a leftover from the Travis CI era and is not
  used any more.
