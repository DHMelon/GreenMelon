"""GreenMelon: a local, terminal-based coding assistant.

GreenMelon runs an Ollama backed agent against the user's hardware.
The package contains:

* agent: conversation loop, tool dispatch, and prompt construction.

* ollama_client: HTTP client and model sizing for the local Ollama server.

* tools: filesystem, search, and edit tools exposed to the model.

* summarize / symbols / _lang_regex: structural indexing of the
workspace so the model can navigate code without rereading whole files.

* cache: on disk cache of summaries, symbols, and usage stats.

* workspace_map: top level directory map shown to the model at startup.

* tui / setup / __main__: user facing entry points.
"""
