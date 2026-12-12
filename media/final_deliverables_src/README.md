# Source of the final deliverables (7 December)

The executive summary, the technical deck and the public video are drawn from `results/` and the rebuilt data by these scripts. Every number on them is read from `results/*.json` or computed from the data when the script runs.

| Folder | Builds | Run |
|---|---|---|
| `figures/` | the charcoal figures (`style.py` palette and fonts, `figs.py` every chart and pitch view) | `python figs.py` |
| `summary/` | one-page executive summary (HTML, printed to PDF with Chromium) | `python make.py` |
| `deck/` | technical presentation (PowerPoint via pptxgenjs, reads the results JSON) and its equation images | `python eqs.py`, then `node build.js` |
| `video/` | 3-minute public video: one encoded file per scene, joined, captions burned in from an ASS file; narration guide | `python scenes.py render 1 2 3 4 5 6 7 8 9`, `python scenes.py join`, `python guide.py` |

Showcase moment: Düsseldorf v Kaiserslautern (match J03WR9), first half, cutoff index 55519 (37:01), a match held out of training in its leave-one-match-out fold. Paths are relative to this folder (results and submission three levels up); set `F4E_DATA` to the rebuilt data folder before running.
