# fiber-mosaic

[![License](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
![Code Style](https://img.shields.io/badge/code%20style-black-black)
![Python](https://img.shields.io/badge/python->=3.12-blue?logo=python)
![Interrogate](https://img.shields.io/badge/interrogate-100.0%25-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)

Python package for loading and processing fiber photometry data, built on
SpikeInterface. It is part of the [photon-mosaic](https://photon-mosaic.org)
project.

## Vocabulary

fiber-mosaic is a thin domain layer on top of
[SpikeInterface](https://github.com/SpikeInterface/spikeinterface) (SI). We
reuse SI's lazy I/O, multi-segment and serialization machinery, and rename the
ephys vocabulary to fiber-photometry vocabulary where the meaning differs.

| Term | Meaning in fiber-mosaic | SpikeInterface equivalent |
| --- | --- | --- |
| **fiber** | One spatial recording site (an implanted optical fiber). Identified by `fiber_ids`. | channel (`channel_ids`) |
| **fluorescence** | The measured signal, shape `(n_samples, n_fibers)`. Read with `get_fluorescence(fiber_ids=...)`. | traces (`get_traces`) |
| **recording** | The data for **one illumination band** (e.g. green 470 nm, isosbestic 415 nm), across all fibers. One `BaseFiberPhotometryRecording` per band. | `BaseRecording` |
| **name** | Free-text label of a recording (e.g. `"470nm"`, `"iso"`). Not a physical axis. | recording `name` |
| **recording group** | A dict-like collection of `BaseFiberPhotometryRecording` instances, one per band of an experiment (`name -> recording`). All members must share the same `fiber_ids` in the same order. Each band keeps its own timebase, so the group does not merge them into one trace matrix. | no equivalent |
| **segment** | A contiguous block of samples within a recording. Owns the raw arrays; the recording owns the metadata. | segment |
| **stream** | A data stream available in a source file, discovered with `get_streams()` before loading. | stream |
| **times** | One 1-D timestamp vector per segment, shared by every fiber of a band. Each band keeps its own timebase. Set with `set_times`, read with `get_times`. | `set_times` / `get_times` |

Per-fiber properties (set with `rec.set_property`) are `fiber_location`,
`indicator`, `excitation_nm` and `emission_nm`.

### A note on the word "channel"

"Channel" is used inconsistently in the fiber photometry literature, so
fiber-mosaic avoids it in its public API.

- In fiber-mosaic, and because we sit on SI, **channel means fiber** (the
  spatial axis): `fiber_ids` are passed straight through as SI's
  `channel_ids`.
- Some papers (e.g. Kim et al. 2016) use "channel" for the **color/band**,
  nested per fiber, which is the opposite convention.
- NWB's fiber photometry extensions (`ndx-fiber-photometry`,
  `ndx-photometry`) avoid the word entirely and use "fiber" and "wavelength"
  as separate axes.

Color/band is a separate axis from fiber: it is the set of recordings in a
group, never a channel dimension.

## Installation

To use the software, in the root directory, run:
```bash
pip install -e .
```

To plot recordings with `fiber_mosaic.widgets`, add the `widgets` extra
(matplotlib, plus ipywidgets and ipympl for interactive notebook plots):
```bash
pip install -e .[widgets]
```

To develop the code, run:
```bash
pip install -e .[dev]
```

### Test data and Git LFS

The sample recordings under [`resources/`](resources/README.md) are stored in
[Git LFS](https://git-lfs.com). Install it **before** cloning, then pull the data:

```bash
git lfs install
git lfs pull
```

Without `git-lfs`, those files check out as small text pointers rather than real
recordings, and the format tests fail with confusing parse errors. If you cloned
first and installed LFS afterwards, `git lfs pull` fixes it in place.

## Examples

A runnable walkthrough lives in [`examples/quickstart.ipynb`](examples/quickstart.ipynb): building named recordings, reading fluorescence with the fiber-native API, attaching timestamps with `set_times`, bundling recordings into a `FiberPhotometryRecordingGroup`, discovering streams with `get_streams`, processing, and plotting raw or processed signals with `plot_fluorescence`.

The notebook is committed **without cell outputs** to keep diffs small. To populate the outputs, install Jupyter, then run it:

```bash
pip install -e .[dev]
pip install jupyter

# run interactively in the browser:
jupyter notebook examples/quickstart.ipynb

# or execute top-to-bottom and write the outputs back in place:
jupyter nbconvert --to notebook --execute --inplace examples/quickstart.ipynb
```

## Contributing

### Linters and testing

There are several libraries used to run linters, check documentation, and run tests.

- Please test your changes using **pytest**, which will run the tests and log a coverage report:

```bash
pytest
```

- Use **interrogate** to check that code is well documented:

```bash
interrogate .
```

- Use **ruff** to lint code and sort imports:

```bash
ruff check .
```

- Use **black** to automatically format the code into PEP standards:

```bash
black .
```

### Pull requests

For internal members, please create a branch. For external members, please fork the repository and open a pull request from the fork. We'll primarily use [Angular](https://github.com/angular/angular/blob/main/CONTRIBUTING.md#commit) style for commit messages. Roughly, they should follow the pattern:

```text
<type>(<scope>): <short summary>
```

where scope (optional) describes the packages affected by the code changes and type (mandatory) is one of:

- **build**: Changes that affect build tools or external dependencies (example scopes: pyproject.toml, setup.py)
- **ci**: Changes to our CI configuration files and scripts (examples: .github/workflows/ci.yml)
- **docs**: Documentation only changes
- **feat**: A new feature
- **fix**: A bug fix
- **perf**: A code change that improves performance
- **refactor**: A code change that neither fixes a bug nor adds a feature
- **test**: Adding missing tests or correcting existing tests

### Semantic Release

The table below, from [semantic release](https://github.com/semantic-release/semantic-release), shows which commit message gets you which release type when `semantic-release` runs (using the default configuration):

| Commit message                                                                                                                                                                                   | Release type                                                                                                    |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `fix(pencil): stop graphite breaking when too much pressure applied`                                                                                                                             | ~~Patch~~ Fix Release, Default release                                                                          |
| `feat(pencil): add 'graphiteWidth' option`                                                                                                                                                       | ~~Minor~~ Feature Release                                                                                       |
| `perf(pencil): remove graphiteWidth option`<br><br>`BREAKING CHANGE: The graphiteWidth option has been removed.`<br>`The default graphite width of 10mm is always used for performance reasons.` | ~~Major~~ Breaking Release <br /> (Note that the `BREAKING CHANGE: ` token must be in the footer of the commit) |

### Documentation

To generate the rst files source files for documentation, run:

```bash
sphinx-apidoc -o doc_template/source/ src
```

Then to create the documentation HTML files, run:

```bash
sphinx-build -b html doc_template/source/ doc_template/build/html
```

More information on sphinx installation can be found [here](https://www.sphinx-doc.org/en/master/usage/installation.html).
