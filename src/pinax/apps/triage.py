import marimo

__generated_with = "0.13.0"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Gate 1 — Triage

    Human approval gate for newly crawled document revisions. Nothing here
    runs automatically and nothing downloads file contents.

    1. Run `uv run pinax crawl` first, then open this notebook.
    2. Review each pending row: `path`, `size_bytes`, `mtime_utc`, and the
       heuristic `recommendation` (a filename hint only — it never decides).
    3. Select the rows to act on, pick **approve** or **ignore**, and press
       the button. Unselected rows stay pending and can be revisited later.
    4. Decisions bind to the exact revision token. If the source file
       changed since the last crawl, the backend rejects the submission —
       re-run `uv run pinax crawl` and decide again.
    """)
    return


@app.cell
def _():
    import os
    from pathlib import Path

    import marimo as mo

    from pinax.triage import pending_delta, record_decisions

    project_root = Path(os.environ.get("PINAX_PROJECT_ROOT") or Path.cwd())
    return mo, pending_delta, project_root, record_decisions


@app.cell
def _(mo):
    get_refresh, set_refresh = mo.state(0)
    return get_refresh, set_refresh


@app.cell
def _(get_refresh, mo, pending_delta, project_root):
    get_refresh()
    rows = pending_delta(project_root)
    summary = mo.md(
        f"**{len(rows)} pending revision(s)** in the latest crawl snapshot."
        if rows
        else "**No pending revisions.** Run `uv run pinax crawl`, "
        "or reload this notebook after deciding."
    )
    return rows, summary


@app.cell
def _(mo, rows, summary):
    table, decision, submit = None, None, None
    if rows:
        table = mo.ui.table(rows, selection="multi")
        decision = mo.ui.dropdown(options=["approve", "ignore"], value="approve")
        submit = mo.ui.run_button(label="record decisions")
        body = mo.vstack(
            [summary, table, mo.hstack([decision, submit], justify="start")]
        )
    else:
        body = summary
    body
    return decision, submit, table


@app.cell
def _(decision, mo, project_root, record_decisions, set_refresh, submit, table):
    outcome = "Select rows, choose approve or ignore, then press the button."
    if submit is not None and submit.value and table is not None and table.value:
        selected = [
            {
                "doc_id": row["id"],
                "revision": row["revision"],
                "decision": decision.value,
            }
            for row in table.value
        ]
        try:
            appended = record_decisions(project_root, selected)
            outcome = f"Recorded {appended} decision(s); view will refresh."
            set_refresh(lambda value: value + 1)
        except Exception as exc:
            outcome = f"Rejected: {exc}"
    mo.md(outcome)
    return


if __name__ == "__main__":
    app.run()
