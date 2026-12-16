"""Where the campaign data folder is.

Order: the ``EYELAB_CAMPAIGN_DATA`` environment variable, else ``python/campaign_runs`` (the historical default,
gitignored). The data can live off the repository, e.g. on another drive::

    setx EYELAB_CAMPAIGN_DATA D:\\Eyelab\\data\\campaign-0.5

``--root`` on the command line, and the GUI's last used folder, still win over both.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "EYELAB_CAMPAIGN_DATA"
LEGACY_ROOT = Path(__file__).resolve().parent.parent / "campaign_runs"


def default_root() -> Path:
    env = os.environ.get(ENV_VAR, "").strip()
    return Path(env).expanduser() if env else LEGACY_ROOT
