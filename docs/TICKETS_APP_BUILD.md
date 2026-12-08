# Building the tickets app (Excel + RAG)

Use **`tickets.xlsx`** for dashboards, tables, and numeric chat. Use **`tickets-rag-knowledge.pdf`** for per-ticket RAG: **ticket ID**, **description (problem)**, **solution (2–3 paragraphs)**.

## Files

| File | Builder upload | Role |
|------|----------------|------|
| [`tickets.xlsx`](../tickets.xlsx) | **Cloud** icon (data) | Rows → tables, KPIs, aggregations in chat |
| [`tickets-rag-knowledge.pdf`](../tickets-rag-knowledge.pdf) | **Sparkles** icon (RAG) | Ticket ID + problem + solution text per ticket |

## Prompt example

```text
Build an IT service desk app (Dashboard, Analytics, Reports) with RAG chat and LLM observability.
Track laptop support tickets: ticket_id, requester, asset, category, priority, status, agent, resolution.
Use uploaded ticket data for charts and counts. Use uploaded RAG for problem/solution answers by ticket ID.
```

## Steps in Agentic Builder

1. Paste the prompt above.
2. **Data:** attach `tickets.xlsx` (CSV/Excel button).
3. **RAG:** attach `tickets-rag-knowledge.pdf` (RAG / sparkles button).
4. Save requirement → Plan → Generate Code → deploy.

## Example chat questions

**Data (from Excel):**

- How many tickets are `critical`?
- How many are `in_progress` for Kiran?
- List open `wifi_network` tickets.

**RAG (from knowledge doc):**

- What was the problem on VLS-1003?
- What is the solution for VLS-1017?
- Summarize the solution for VLS-1005.

**Combined:**

- How many open Wi‑Fi tickets? (Excel) What is the solution on VLS-1017? (RAG)

Regenerate RAG after editing `tickets.xlsx`: `python scripts/build_tickets_rag_from_xlsx.py`

## API (optional)

- Data parse: `POST /app-builder/source-file` with `tickets.xlsx`
- RAG parse: `POST /app-builder/rag-document` with `tickets-rag-knowledge.pdf`

Stored on the app as `plan_json.source_upload` and `plan_json.rag_upload`, then embedded in `data.json` as datasets + `meta.ragDocuments`.