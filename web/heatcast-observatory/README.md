# HeatCast — Heatwave outlook

A focused interface for people exploring local heatwave signals. Uses the saved project outputs and the real GFS weather feed; no placeholder forecasts.

## Preview

From the project root:

```bash
python3 -m http.server 8787 --bind 127.0.0.1 --directory web/heatcast-observatory/dist
```

Open http://127.0.0.1:8787. A web server is required for JSON loading.

## User journey and design rationale

1. **Choose your outlook:** select one of seven supported locations and a 1, 3 or 7 day lead. Live mode derives the target date from that lead. Past examples allow date selection within the archived July–September 2026 test period.
2. **Read the forecast:** see the location, target date, heatwave signal, probability and verification status together. The next-step text explains how to use the result when planning.
3. **See the temperatures:** inspect the daily maximum temperature and local hot-day threshold. In past examples, compare the frozen forecast with the later ERA5 observations.
4. **Interpret when needed:** expand the explanation for the event definition, probability cutoff, source and limitations.

Live outlook is the default because the main user question concerns upcoming heat. Past examples provide an understandable way to examine reliability. Research navigation, the map, regional score rankings, event-onset controls and the download library were removed from the interface to keep attention on that question. Research datasets, Python models and reports remain available in the repository.

The interface fixes the event to an ongoing heatwave: the third or later consecutive hot day above the seasonal 90th-percentile reference. One event definition keeps the result consistent throughout the page.

## Forecast scope

Live temperatures come from Open-Meteo with GFS explicitly selected. Summer probabilities use the existing experimental joint-error correction; outside May–September, only temperatures are shown. Live future outcomes are unverified. Feed failures produce an explicit error with a retry and access to past examples.

Archived examples show saved adjusted GFS probabilities and later ERA5 outcomes. These are research results, not operational public safety alerts. Users should consult official local heat advisories for safety decisions.

## Refresh and verify data

```bash
python3 web/heatcast-observatory/scripts/export_data.py
python3 web/heatcast-observatory/scripts/check_export.py
node web/heatcast-observatory/scripts/check_data.mjs
node --check web/heatcast-observatory/dist/app.js
```

The exporter maintains the research artifacts as well as the issued forecasts. The frontend loads only the manifest, issued forecasts and live adjustment model. The shared `model.mjs` calculation is checked against all 3,570 archived Python predictions.
