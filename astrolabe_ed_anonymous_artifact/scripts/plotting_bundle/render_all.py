
from __future__ import annotations
import importlib

MODULES = [
    "render_fig1",
    "render_fig2",
    "render_fig3",
    "render_fig4",
    "render_fig5",
    "render_fig6",
    "build_tables",
]

def main():
    for m in MODULES:
        importlib.import_module(m).main()

if __name__ == "__main__":
    main()
