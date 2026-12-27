# The live service and its data format

FastAPI at `http://localhost:8000`. Start it with `uv run signalforge serve`
(add `--no-llm` to never call Gemini). It serves the page in `src/signalforge/serve/web/`; files
next to `index.html` are at `/web/...`. All times are log time, ISO without a zone:
`"2005-11-21T10:20:00"`. Nothing at or after the replay clock is ever sent.

## Calls the page makes

| Call | Body | Answer |
| --- | --- | --- |
| `GET /api/summary` | | `{"first_day","last_day","speeds":[1,60,300,1000],"racks":["R00",...],"forecast":{"incidents":136,"warned":8,"false_alarms_per_day":0.44,"period":"15 Nov 2005 to 3 Jan 2006"}}` |
| `GET /api/state` | | a `snapshot` (below) |
| `POST /api/replay` | any of `{"playing":true,"speed":300,"at":"2005-11-21T00:00:00"}` | the new `clock` |
| `POST /api/decision` | `{"incident":481,"approve":true,"note":""}` | `{"incident","approve","decided_at","experts_type"}`; 404 unknown incident, 409 no report yet or already decided |
| `GET /api/stream` | | server-sent events (below) |

`at` is a jump (forwards or backwards). It starts a new `run` and pushes a fresh `snapshot`.

## Events on `/api/stream` (event name, then JSON data)

Every payload carries `"run"`: ignore anything whose run is not the latest snapshot's.

- `snapshot`: first event on connect and after each jump. Replace everything on screen with it.
  `{"run","day_start","clock":{...},"bins":[...],"incidents":[...],"warnings":[...],"reports":[...],"repeat_chips":[...]}`
  It covers the current day from 00:00 to the clock, plus an incident still active from before.
- `clock`: about 4 a second while playing.
  `{"run","now","speed","playing","active_incident":481|null}`
- `bins`: changed 10-minute bins. Values are totals so far, so overwrite, do not add.
  `{"run","bins":[{"t":"2005-11-21T10:20:00","rack":"R30","lines":120,"alerts":4}]}`
  `rack` is `null` for lines that name no rack. Bins with no lines are not sent.
- `incident`: when one starts, grows or ends. Overwrite by `id`.
  `{"run","id","start","last_alert","active","alert_lines","racks":["R30"],"first_chip","first_line"}`
  A new one starts after 30 minutes without an alert. `active` goes false 30 minutes after the last alert.
- `warning`: when the early-warning rule fires, and again when its outcome is known. Overwrite by `id`.
  `{"run","id","t","template_id","message","outcome":"waiting"|"incident"|"nothing","incident":481|null}`
  `incident` means one started 5 to 60 minutes later; `nothing` is sent once 60 minutes have passed.
- `report`: first `{"status":"working"}`, about 5 log minutes into an incident, then the finished one. Overwrite by `incident`.
  `{"run","incident","status":"working"|"ready"|"failed","written_at","type","verdict","racks":[],"summary","claims":[{"text","evidence":["E2"]}],"evidence":[{"id":"E2","tool":"unusual_messages","text":"..."}],"next_step","level":"alarm"|"needs_a_look"|"quiet","confidence":"high"|"medium"|"low","confidence_why","source":"gemini"|"rules","decision":null|{"approve","decided_at","experts_type"},"error":null}`
  `source` is `rules` when Gemini is off or out of free calls, so the page shows it.
- `repeat_chips`: at each midnight of the replay.
  `{"run","as_of","chips":[{"chip":"R00-M0-NC-I:J18-U11","dates":["2005-07-02",...]}]}` (only past single-chip incidents, two or more)
- `day`: midnight passed. Clear the day view; new bins follow. `{"run","day_start"}`

At high speed the agents cannot keep up with the clock, so a report may arrive after the
incident has ended. The replay does not pause for it.

## Model health

`GET /api/health`: `weeks` (drift), `kinds_limit`, `score_limit`, `retraining` and `hdfs`. Made by
`signalforge monitor`, 404 before that. The numbers are explained in `docs/reports/phase-5.md`.

## Where alerts come from

An incident starts at the first line that BGL's own operators marked as an alert. A real
installation would not have those marks and would need its own trigger. The marks' *names* (the
kind of fault) are kept out of the engine and are sent only after a decision.
