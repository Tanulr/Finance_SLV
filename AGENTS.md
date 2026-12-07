# Finance project working rules

- This workspace and chat are dedicated to the finance project in SLV_Project.
- Create and edit project files, run analyses, and install necessary project packages without routine confirmation.
- Do not modify files outside this project or install packages globally.
- Run project Python and package installations through `scripts/python.cmd`, which uses `.venv/Scripts/python.exe` and project-local cache and temporary directories.
- Install packages with `& ./scripts/python.cmd -m pip install <packages>`; run code with `& ./scripts/python.cmd <script.py>`.
- Keep data, results, caches, and temporary files inside the project wherever configurable.
- Preserve existing files and user work. Network and sandbox restrictions still apply.
- A virtual environment isolates dependencies, not filesystem access; retain workspace-restricted permissions.
