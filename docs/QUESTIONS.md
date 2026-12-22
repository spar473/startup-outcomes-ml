# Open questions for Kevin

Nothing here blocked the work. Each entry says what was done in the meantime.

## Data and licences

1. **Which copy of each Kaggle dataset did you download?** File names and sizes match these pages, and
   the licences below were read there on 2026-12-23. Please confirm the pages are right.
   - `crunchbase2013`: kaggle.com/datasets/justinas/startup-investments, CC BY 4.0. The official
     snapshot page (data.crunchbase.com/docs/2013-snapshot) returned 404.
   - `crunchbase_flat`: kaggle.com/datasets/arindam235/startup-investments-crunchbase, "CC0: Public
     Domain".
   - `success923`: kaggle.com/datasets/manishkc06/startup-success-prediction, "CC0: Public Domain".

   A Kaggle uploader may not hold the rights to Crunchbase data, so the two CC0 labels are weak
   evidence. *Meanwhile:* both stay "unconfirmed" in the registry and only aggregates are published.
2. **The data folder is inside the clone** (`startup-data/`), while AGENTS.md rule 6 and `docs/DATA.md`
   ask for a folder outside it. *Meanwhile:* it was left where you put it, and git ignores the whole
   folder. To move it out, set `STARTUP_DATA` to the new path; nothing else changes.
