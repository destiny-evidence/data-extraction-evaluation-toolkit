# Installation

This page shows different ways to install `deet` across platforms and use-cases

## Quick install (Windows)

Windows users can install `deet` with a single command.
The installer sets up [uv](https://docs.astral.sh/uv/) if it is missing or too old, then installs `deet` from PyPI.
Open PowerShell (press the Windows key, type "powershell", and press Enter), then run:

```powershell
irm https://raw.githubusercontent.com/destiny-evidence/data-extraction-evaluation-toolkit/development/install.ps1 | iex
```

When it finishes, run `deet --help` to check.

It is a plain PowerShell script — you can
[read it first](https://github.com/destiny-evidence/data-extraction-evaluation-toolkit/blob/development/install.ps1)
before piping it to `iex`.

The installer does not install [pandoc](#installing-pandoc), which is only needed to work with full-text PDFs.

??? note "Options (forcing a reinstall)"

    To reinstall `deet` even if it is already present, for example to upgrade, fetch the script first so it can take arguments:

    ```powershell
    & ([scriptblock]::Create((irm https://raw.githubusercontent.com/destiny-evidence/data-extraction-evaluation-toolkit/development/install.ps1))) -Force
    ```

    To install a branch or a feature that is not yet released, follow [Installing from a specific branch](#installing-from-a-specific-branch).

If you would rather install each piece yourself — or you are on macOS or Linux — follow the manual
steps below.

## Basic setup and dependencies

### Accessing the terminal

=== "Windows"
    Press the windows key, type "powershell", and press enter. This is your command line.
=== "Mac/Linux"
    If you a mac user, open the terminal from `Applications` -> `Utilities` -> `Terminal`.

    If you are Linux user, press `Ctrl` + `Shift` + `t`

If you are using an IDE, like VS Code or PyCharm, you can also open the integrated terminal.

### Installing a package manager

=== "Windows"
    A package manager is a tool that makes it easier to install other command line tools. You could use either [scoop](https://scoop.sh/) or [cholatey](https://chocolatey.org/).

    We recommend scoop, as it does not require admin privileges to install packages. If you prefer chocolatey, replace `scoop install X` with `choco install X` in the following commands.

=== "Mac/Linux"
    Mac/linux systems come with package managers included. For mac users, this is `brew`, for (Debian) linux users, this is `apt`.

### Installing pandoc

If you want to use deet with full-texts pdfs, as opposed to abstracts, or pre-processed markdown files, you will need to have installed [`pandoc`](https://pandoc.org/), a widespread open source file/document conversion utility.

=== "Windows"

    ```bash
    scoop install pandoc
    ```

    ??? note "Manual Pandoc installation"

        ### Manual pandoc installation

        If, for any reason, pandoc installation did not work as expected, you can attempt to install pandoc manually. Follow these instructions to do so and check whether installation was successful.

        #### 1. Installation

        There are multiple options. The first and possibly best one is using an installer file provided via GitHub. For the most recent release, visit:

        - <https://github.com/jgm/pandoc/releases>

        Select the `.msi` file from the latest release (e.g. `pandoc-3.8.3-windows-x86_64.msi` for release 3.8.3, as of January 2026) and run the installer by double-clicking on it.

        Alternatively, one may download the ZIP file from the link above, unpack it, and move the binaries to a directory of your choice (not tested; more information is available via the link below).

        For other options (Chocolatey or Winget package manager, or Conda Forge), see:

        - <https://pandoc.org/installing.html>

        **Note:** Using the `.msi` method should remove older versions of Pandoc and update PATH variables automatically, while other methods may cause multiple versions to be installed.

        ---

        #### 2. Verifying that Pandoc works

        These instructions are taken from:

        - <https://pandoc.org/getting-started.html>

        ##### Steps

        1. Search for `cmd` in the Windows Start menu to launch **Command Prompt**. It should also be possible to use **Windows PowerShell**.
        2. If you are using `cmd`, type the following before using Pandoc to set the encoding to UTF-8:

        ```batch
        chcp 65001
        ```

        3. Type the following and press Enter to check if Pandoc is installed:

        ```batch
        pandoc --version
        ```

        It should say something like:

        _pandoc 3.8.3_
        _Features: +server +lua_
        _Scripting engine: Lua 5.4_
        _User data directory: C:\Users\YourUserName\AppData\Roaming\pandoc_
        _Copyright (C) 2006-2025 John MacFarlane. Web: <https://pandoc.org>_

        _This is free software; see the source for copying conditions. There is no_
        _warranty, not even for merchantability or fitness for a particular purpose._

        4. Navigate to a directory of your choice using the `cd` command.
        See: <https://stackoverflow.com/questions/17753986/how-to-change-directory-using-windows-command-line>
        (This link is useful if you need to switch to a different drive.)

        5. Create a new directory to test Pandoc:

        ```batch
        mkdir pandoc-test
        ```

        6. Navigate into the new directory:

            ```batch
        cd pandoc-test
        ```

        It should now show `pandoc-test` before the blinking cursor in the command prompt.
        If the directory is not shown, run:

            ```batch
        echo %cd%
        ```

        7. Outside the command prompt (using Notepad, for example), create a file called `test1.md` in your `pandoc-test` directory. If Windows is hiding file extensions then please make sure that the displayed file name corresponds to the actual file name, and that no hidden  '.txt' extension is added. Paste the following text into your file, then save the file.

        ```text
        ---

        title: Test
        ...

        # Test!

        This is a test of *pandoc*.

        - list one
        - list two

        ```

        8. Back in the command prompt (still in the `pandoc-test` directory), type  `dir` and press Enter. You should see `test1.md` listed.

        9. Convert the file to HTML by typing:

        ```batch
        pandoc test1.md -f markdown -t html -s -o test1.html
        ```

        **Info:**
        - `test1.md` tells Pandoc which file to convert.
        - `-s` creates a _standalone_ file with a header and footer.
        - `-o test1.html` specifies the output file name.

        Note that `-f markdown` and `-t html` could be omitted, since the default is to convert from Markdown to HTML.

        10. Type the following to open the HTML file in your browser:

            ```batch
            .\test1.html
            ```

            Alternatively, open the folder in File Explorer and double-click `test1.html`.

        ---

        #### 3. Completion

        If the HTML file opens and displays well then you have successfully installed Pandoc and converted a Markdown file to HTML.

=== "Mac"
    ```bash
    brew install pandoc
    ```

=== "Linux"
    ```bash
    sudo apt install pandoc
    ```

### Installing a python package manager

We recommend installing uv to manage python packages. This can also be used to install deet as a standalone cli app.
=== "Windows"

    In windows, the easiest way to do install uv is using your package manager.
    ```bash
    scoop install uv
    ```

=== "Mac/Linux"

    In Mac/Linux, we recommend you install uv using the [standalone installer](https://docs.astral.sh/uv/getting-started/installation/#__tabbed_1_1)

!!! warning "Updating uv"
    Deet requires a recent version of uv, and uv will refuse to run in the repository if it is too old.
    Older versions bundle outdated certificate authority lists, which matters for the security of package downloads.

    Update uv before installing deet.
    If you installed uv with the standalone installer, run `uv self update`.
    If you installed it with a package manager, update it there, for example `scoop update uv`.

    Python also needs to be recent.
    Run `uv python upgrade` to update the Python versions that uv manages.
    Existing environments keep the Python they were created with, so reinstall an existing CLI installation with `uv tool install --reinstall destiny-deet`.

Now you have the basics set up, continue to [CLI users](#cli-users) if you want to use the CLI, or [package users](#package-users) if you want to use deet as a package, or to [contributors](#contributors) if you want to contribute to `deet`.

## Installing git

Git is a versioning tool that is used here to install the deet package, which is stored on Github.

=== "Windows"
    On windows machines, install git using your package manager:
    ```sh
    scoop install git
    ```
=== "Mac"
    Type `git --version` to verify that git is installed, otherwise run `xcode-select --install`

=== "Linux"
    Install git using your package manager, e.g. `sudo apt install git` on Debian/Ubuntu

## CLI users

If you just want to use the CLI, we recommend you install the package globally into an isolated managed environment. You can do this using `uv tool install <package>`.

To install `deet` from PyPI, where it is published as `destiny-deet`

```bash
uv tool install destiny-deet
```

Now you are ready to use `deet`. To test this, run

```bash
deet --help
```

If you need an optional feature such as the semantic keyword extractor, see [Installing optional features](#installing-optional-features).

### Installing from a specific branch

If a feature you want to use is being actively worked on, and is not yet released, you can install a specific branch of deet directly from GitHub. For example

```bash
uv tool install git+https://github.com/destiny-evidence/data-extraction-evaluation-toolkit.git@development
```

will install deet from the development branch.

## Package users

You can also use deet as a python package, within another project.

Assuming you are using UV to manage dependencies within your project, you can add deet via

```bash
uv add destiny-deet
uv sync
```

or, with pip, `pip install destiny-deet`. To use a specific branch of deet, add `git+https://github.com/destiny-evidence/data-extraction-evaluation-toolkit.git@branch` instead.

## Installing optional features

Some of deet's features rely on heavier libraries that are not installed by
default. These live behind optional *extras*, which you opt into by naming them
in square brackets.

| Extra          | Enables                                                  |
| -------------- | -------------------------------------------------------- |
| `semantic`     | the semantic keyword extractor and opt-in `semantic_match_rate` (`fastembed`) |
| `parsers`      | extra document parsers (`marker-pdf`, `pypandoc`)        |
| `lang-quality` | language-quality checks (`nltk`)                         |

`semantic_match_rate` uses this extra and stays off until you set
`enable_semantic_metrics: true` in the extraction config, or pass
`--enable-semantic-metrics` to `deet experiments evaluate`. See
[Evaluation](../concepts/evaluation.md#metrics-by-attribute-type).

=== "CLI users"

    Add the extra in brackets before the `@ git+...` source:

    ```bash
    uv tool install destiny-deet[semantic]
    ```

=== "Package users"

    Enable the extra with `--extra` when you add deet:

    ```bash
    uv add --extra semantic git+https://github.com/destiny-evidence/data-extraction-evaluation-toolkit.git
    uv sync
    ```

=== "Contributors"

    In a cloned checkout, sync the extras you need (or `--all-extras`):

    ```bash
    uv sync --extra semantic
    ```

Combine multiple extras with commas, e.g. `[semantic,parsers]` (or repeat
`--extra`). Append `@branch` to the git URL to install extras from a specific
branch.

!!! note "The `parsers` extra also needs pandoc"
    `parsers` installs the Python wrappers; full-text PDF parsing additionally
    needs the pandoc system binary — see [Installing pandoc](#installing-pandoc).

## Contributors

If you want to contribute to deet, you will want to clone the repository.

```sh
git clone git@github.com:destiny-evidence/data-extraction-evaluation-toolkit.git # SSH
# or
git clone https://github.com/destiny-evidence/data-extraction-evaluation-toolkit.git # HTTPS
cd data-extraction-evaluation-toolkit
```

Use uv sync to install dependencies (you may need to re-run this if you switch to another branch)

```sh
uv sync
```

### Activate your virtual environment

=== "Windows"

    ```sh
    source .venv/Scripts/activate
    ```

=== "Mac/Linux"

    ```sh
    .venv/bin/activate
    ```

### Installing pre-commit hooks

Before committing any changes, install `pre-commit` locally (in your activated `venv`).
This will check any committed changes to aid code consistency.

```sh
pre-commit install
```

## Settings and environment variables

`deet` reads settings from a `.env` file in the directory you run it from.
The CLI wizard asks for the Azure AI Foundry key and base and writes them to this file.
For any other provider, add its variables to `.env` and set `provider` in the experiment configuration.
For `azure_ai` and `azure`, `model` is the name of the deployment.

| Provider | Variables | Notes |
|---|---|---|
| `azure_ai` (default) | `AZURE_AI_API_KEY`, `AZURE_AI_API_BASE` | The base is the resource URL, such as `https://your-resource.services.ai.azure.com`. `AZURE_API_KEY` and `AZURE_API_BASE` are used when these are unset. |
| `azure` | `AZURE_API_KEY`, `AZURE_API_BASE` | For classic Azure OpenAI resources, such as `https://your-resource.openai.azure.com`. |
| `openai` | `OPENAI_API_KEY`, optional `OPENAI_API_BASE` | With a base, requests go to an OpenAI-compatible server such as vLLM. The key must be set, to any value if the server does not check keys. |
| `anthropic` | `ANTHROPIC_API_KEY`, optional `ANTHROPIC_API_BASE` | The base defaults to `https://api.anthropic.com`, so an exported `ANTHROPIC_BASE_URL` is ignored. |
| `huggingface` | `HUGGINGFACE_API_KEY`, optional `HUGGINGFACE_API_BASE` | With a base, requests go to a Hugging Face Inference Endpoint. |
| `ollama` | optional `OLLAMA_API_BASE`, `OLLAMA_API_KEY` | The base defaults to `http://localhost:11434`. |

Variables exported in your shell take precedence over `.env`.
