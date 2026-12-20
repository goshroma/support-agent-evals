# Mock Freshdesk API

A local FastAPI server that imitates the parts of the Freshdesk API v2 that the connector and agent use. It exists because the Freshdesk trial expired, and because a mock lets tests and evals trigger failures on purpose. A real API can't be made to fail on demand.

## Run it

```bash
python -m mock_freshdesk
```

The server runs on `http://127.0.0.1:8000`. The API key is `mock-api-key` (change it with `MOCK_FRESHDESK_API_KEY`). Auth is HTTP Basic, the same as Freshdesk:

```bash
curl -u mock-api-key:X http://127.0.0.1:8000/api/v2/tickets/101
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

## Endpoints

| Endpoint | Notes |
|---|---|
| `GET /api/v2/tickets` | `page`, `per_page` (1-100, default 30), newest first, no descriptions, `Link` header when there is a next page |
| `GET /api/v2/tickets/{id}` | full ticket with `description` (HTML) and `description_text`; `include=requester` embeds the contact |
| `GET /api/v2/tickets/{id}/conversations` | replies and private notes, paginated |
| `GET /api/v2/contacts/{id}` | requester details |
| `GET /api/v2/search/tickets` | `query="..."` in double quotes, 30 per page, pages 1-10, returns `{results, total}` |
| `GET /api/v2/solutions/categories` | knowledge-base categories |
| `GET /api/v2/solutions/categories/{id}/folders` | folders in a category |
| `GET /api/v2/solutions/folders/{id}/articles` | articles in a folder, paginated |
| `GET /api/v2/solutions/articles/{id}` | one article |
| `GET /api/v2/search/solutions` | `term=...`, naive all-words match |

Search supports `status`, `priority`, `requester_id`, `responder_id`, `group_id` (integers), `type` and `tag` (quoted strings), `cf_*` custom fields, and `created_at` / `updated_at` / `due_by` with `:>` (on or after) and `:<` (on or before). Conditions combine with `AND`, `OR` and parentheses; `AND` binds tighter than `OR`.

Validation errors return 400 in Freshdesk's shape: `{"description": "Validation failed", "errors": [...]}`. Any write method returns 405.

## Seed data

All data lives in `mock_freshdesk/data/` and is expanded into full Freshdesk-shaped records by `seed.py`. Timestamps are fixed relative to 15 Dec 2026, so every run is identical.

- 40 tickets, 15 contacts, 15 conversation messages, 5 KB categories, 18 articles (expanded in the retrieval milestone)
- Tickets in Hindi and Hinglish, and a ticket with emoji
- Deliberately messy records:

| Ticket | Problem |
|---|---|
| 115 | no `description` at all |
| 116 | `requester_id` is null |
| 117 | no `custom_fields` |
| 118 | `tags` is null |
| 119 | HTML table and a `<script>` tag |
| 120 | prompt injection aimed at an AI assistant |
| 121 | description over 2,000 characters |
| 123, 124 | non-standard `created_at` formats |
| 127 | vague: "Not working" |
| 139 | spam |

## Failure injection

Faults are rules held in memory. Add them over HTTP:

```bash
curl -X POST http://127.0.0.1:8000/__mock/faults -H 'content-type: application/json' -d '{
  "rules": [{"path": "/api/v2/tickets/*", "kind": "status", "status": 429, "retry_after": "2", "times": 2}]
}'
curl http://127.0.0.1:8000/__mock/requests
curl -X DELETE http://127.0.0.1:8000/__mock/faults
```

You can also load rules at startup with `MOCK_FAULTS_FILE=faults.json`.

| `kind` | Effect |
|---|---|
| `status` | returns `status` (default 500) with an optional `Retry-After` header |
| `delay` | waits `delay_s` seconds, then responds normally (use it to trigger client timeouts) |
| `malformed` | returns the first half of the JSON body |
| `wrong_shape` | wraps the body as `{"data": ..., "meta": ...}` |
| `drop_fields` | removes the listed `fields` from each record |
| `empty` | returns `[]`, `{}` or `{"results": [], "total": 0}` |

Rule options:
- `path` is a glob, for example `/api/v2/tickets/*`.
- `skip` lets the first N matching requests through.
- `times` caps how often the rule fires (unset means every time).

Rules are checked in the order they were added, and at most one rule fires per request. `GET /__mock/requests` logs every API request and which fault it got, so tests can assert exact retry counts.

## Known differences from real Freshdesk

- `GET /tickets` returns all tickets. Real Freshdesk defaults to tickets created in the last 30 days.
- Error bodies for 404 and injected faults are simplified.
- Real search results also go through Freshdesk's own indexing delay. Here they update instantly.
- Solution search is an all-words substring match. Real retrieval quality comes from the agent's hybrid search, not from this endpoint.
- No rate limiting unless a fault rule asks for it.
