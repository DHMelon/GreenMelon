# GreenMelon - A Work In Progress

> Coding agent that cares about you, your data and the environment.

GreenMelon is a coding agent tool specifically optimized and designed to run on hardware you already own and save energy and processing power with each token.

## What can it do?

GreenMelon is a lightweight, terminal‑based coding assistant that runs entirely on your local machine using Ollama:

- **Code Understanding** – Builds a workspace map, indexes files with ripgrep, and summarizes each file so the model has context without needing to read the entire source tree.

- **File Manipulation** – Read files in chunks, create new files, or apply targeted edits with a diff preview that you must approve before anything is written.

- **Shell Integration** – Execute arbitrary bash commands to build, test, install dependencies, or inspect system state.

- **Code Generation & Refactoring** – Suggest new functions, classes, or modules; refactor existing code; auto generate documentation or unit tests.

- **Documentation & Explanation** – Produce natural language explanations of code snippets, algorithms, or design patterns, and generate Markdown documentation.

- **Git workflow support** – Show diffs, stage or commit changes, and run common Git commands with a preview.

- **Multi‑language awareness** – Built‑in summarization for Python, TypeScript/JavaScript, Rust, Go, Ruby, Markdown, TOML, and easily extensible to others.

- **Complex workflows** – Chain up to 24 tool calls in a single turn (e.g. search → read → edit → verify) to automate multistep tasks.

- **Safety & privacy** – All inference runs locally via Ollama; destructive operations require your explicit approval; path traversal is blocked to keep edits inside your workspace.

**These capabilities were tested as this tool was created by its own assistance through the process.**

## How to use it

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.ai), and [ripgrep](https://github.com/BurntSushi/ripgrep) installed and available on your `PATH`.

1. **Install Ollama** – Follow [Ollama's instructions](https://ollama.ai) to install the runtime and pull a model (e.g. `ollama pull qwen3.5:9b`).

2. **Clone this repo** – `git clone https://github.com/DHMelon/greenmelon.git && cd greenmelon`

3. **Install GreenMelon as a command** – From the repo root, install it so `greenmelon` is available anywhere on your system:
   - With [uv](https://docs.astral.sh/uv/) (recommended): `uv tool install .`
   - With pip: `pip install .` (use `pip install -e .` for a dev install)

4. **Run the agent** – From any project directory, run `greenmelon`.

5. **Provide a prompt** – Describe what you want to build or fix. The agent will explore your workspace, propose changes, and run commands to verify.

## Safety and Permissions

- **Local-only** – All inference runs locally via Ollama; nothing leaves your machine.

- **Path safety** – File edits are restricted to your workspace root; path traversal is blocked. Just in case.

- **Diff preview** – Before writing, the agent shows a diff preview; you must approve changes.

- **Runaway Prevention** – Shell commands have timeouts and output limits to prevent runaway processes.

## Project Structure

The `greenmelon/` directory contains the core agent implementation:

- **`agent.py`** – The main agent logic: the `Agent` class that orchestrates the conversation loop, tool dispatch, system prompts, and message handling with Ollama.

- **`tools.py`** – Implements the tool surface: `read`, `ls`, `search`, `write`, `edit`, `fs_op`, and `shell`. Includes path safety checks and diff previews.

- **`ollama_client.py`** – Async HTTP client for communicating with Ollama, with configurable model, host, and inference options.

- **`summarize.py`** – File summarization logic that extracts docstrings, classes, functions, and exports from source files to build context without sending full file contents.

- **`symbols.py`** – Fast `name → file:line` symbol lookup across the workspace.

- **`_lang_regex.py`** – Per-language symbol extractors shared by `summarize.py` and `symbols.py`.

- **`cache.py`** – On-disk cache of summaries, symbols, and usage stats (stored under `~/.greenmelon`, outside your project tree).

- **`tui.py`** – Terminal user interface for interactive sessions.

- **`workspace_map.py`** – Builds a directory tree representation of your workspace for context.

- **`setup.py`** – First run preflight checks and the interactive model picker shown before the TUI launches.

- **`__main__.py`** – Entry point for running the agent.

## But why...?

Currently [%1.5 - %2](https://www.iea.org/reports/energy-and-ai/energy-demand-from-ai) of the global emission comes from data centers used for the AI tools people use every day. Beyond the effects of such tools on critical thinking skills that we will feel in the coming years, their environmental impact will be felt much sooner and much stronger.

To put that number in perspective here is a few countries with relatively large populations and their global emission in comparison:

| Country | Population | %x of Global Emission                                                   |
| -------- | ---------- | ----------------------------------------------------------------------- |
| Germany  | 83.6M      | [%1.58](https://www.iea.org/countries/germany)                          |
| Thailand | 71.6M      | [%0.7](https://www.iea.org/countries/thailand)                          |
| Canada   | 41.5M      | [%1.51](https://www.iea.org/countries/canada)                           |
| Japan    | 122.5M     | [%2.69](https://www.iea.org/countries/japan)                            |
| Spain    | 49.68M     | [%0.58](https://www.iea.org/countries/spain)                            |
| AI       | 0          | [%1.5](https://www.iea.org/reports/energy-and-ai/energy-demand-from-ai) |

AI focused data centers cause the same global emission a country with about 40-80 million people produces (this wide range is due to significant difference in renewable and clean energy infrastructure present in different countries, but the point still holds).

This has rather horrifying implications for the environment as this number keeps growing and [data](https://www.iea.org/reports/energy-and-ai/energy-demand-from-ai) suggests by 2030 the electricity consumption by these data centers will almost reach the energy used by the United States, which is almost 17% of global emissions.

This is why I believe even the tiniest of nudge, or even the simple motivation, to work on decentralizing AI and focusing on local hardware capabilities is incredibly important. No matter the success of the project, it is about changing the thought around AI and advertising the idea that it does not need to depend on these data centers.

I obviously am very much aware that this tool is not the best thing ever that is going to solve all of these problems or achieve any significant stride in the direction I want this field to go.

This simple passion projects entire purpose is to provide an example tool to show that people way smarter, talented and more experienced than me can stride in the same direction of local tools designed with consumer hardware in mind to create things that are genuinely incredible and have a positive overall impact.

(Also this whole thing is a bit of an excuse for me to research and write about something I am very personally passionate about as you can clearly tell.)

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are more than welcome as I stated in the personal views section! Feel free to improve, iterate and edit any and all parts of this project.

## Acknowledgments

- [IEA](https://www.iea.org) - Research Data
- [Ollama](https://ollama.ai) - Framework / Runtime Engine
- [Ripgrep](https://github.com/BurntSushi/ripgrep) - File Search
