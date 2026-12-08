"""
METABRIC Explorer: entry point.
Layout: header (page tabs, patient counter, reset, help) + filter sidebar +
selection bar + the current page (pages/*.py, registered with Dash Pages).
"""

import sys
import threading

import dash
from dash import Dash, dcc, html

from src.data import EMPTY_MANUAL, load_data
from src.figures import register_template

try:
    load_data()  # read and clean the CSV once, at start-up (cached afterwards)
except FileNotFoundError as error:  # the CSV is not in data/
    sys.exit(f"\n{error}\n")

register_template()


def _warm_up_umap() -> None:
    """UMAP compiles its code the first time it runs, which adds ~15-20 s to the first
    'Run'. This avoids delay for the user at first time."""
    try:
        import numpy as np

        from src.analysis import umap
        umap(np.random.default_rng(0).normal(size=(60, 5)), n_neighbors=5)
    except Exception:  # It is ok if it fails, just an optimization
        pass


threading.Thread(target=_warm_up_umap, daemon=True).start()

app = Dash(
    __name__,
    use_pages=True,
    title="METABRIC Explorer",
    suppress_callback_exceptions=True  # to not complain in a current layout that an ID does not exist
    )

# importing src.layout also registers the app-wide callbacks
from src.layout import header, help_panel, selection_bar, sidebar  # noqa: E402

# key for storing values without needing to reloading them.
app.layout = html.Div([
    dcc.Location(id="url"),
    dcc.Store(id="filtered-ids"),
    dcc.Store(id="selected", data=None),
    dcc.Store(id="manual-filter", data=EMPTY_MANUAL),
    dcc.Store(id="cluster-result", data=None),     # last projection + clustering (Clusters page), used app-wide
    dcc.Store(id="help-seen", storage_type="local"),  # the guide opens by itself on the first visit only
    header(),
    help_panel(),
    html.Div([
        sidebar(),
        html.Main([selection_bar(), dash.page_container], className="content"),
    ], className="body"),
], className="app")


if __name__ == "__main__":
    app.run(debug=False)
