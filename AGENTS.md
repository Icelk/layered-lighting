# My learnings

- Single-file HACS integration in `custom_components/icelk_layered_lighting/`; almost all logic lives in `async_setup_entry` in `__init__.py` as closures over per-entry state (`lights`, `layers`, `overrides`, `lights_loaded`, `resolving_layers`, etc.).
- `sensor.py` / `switch.py` are thin entities fed definitions stored in `get_data(hass, entry)`; `own_update()` pushes state directly.
- Lights are updated by invoking per-layer callbacks stored in `device_callbacks`; `resolve_layers()` builds them and must reset `resolving_layers` (guarded by try/finally now) or the background `runtime()` loop silently stops updating.
- Manual override expiry is lazily checked in `update_light()`, so it only fires when `update_layers()` runs (background `runtime()` loop, layer toggles, override switch).
- `async_extract_entity_ids(call)` has no `hass` arg in HA >= 2026 (dev branch).
- `ruff format`/`ruff check` are available; the file has pre-existing style warnings.
