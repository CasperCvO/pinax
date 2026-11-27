import marimo

__generated_with = "0.13.0"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Gate 2 — Review extracted revisions

    Human gate between extraction and publication. Rows show screening
    results (candidate pages are **recommendations, not vision output** —
    no vision ran), locator limitations, and exact normalized-text
    duplicate hints.

    - **ready**: mark the selected revision publishable. Exactly one
      revision per document can be ready; marking a new one supersedes the
      previously ready revision of the same document. Selecting **ready**
      on a superseded row restores it: the current ready revision of that
      document is retired in favour of the restored revision — unrelated
      supersession targets on other documents are unaffected.
    - **superseded**: retire the selected revision. You must pick a target
      revision that is already ready — on the same document or another
      document. Dangling, self-referencing, or same-batch-retired targets
      are rejected.
    - Screening flags (`.docx` approximate pages, `.xlsx` text-only,
      `.pptx` slide candidates) describe extraction limits; they are not
      visual analysis and imply no vision approval.

    Run `uv run pinax publish` after deciding to rebuild `data/current`.
    """)
    return


@app.cell
def _():
    import os
    from pathlib import Path

    import marimo as mo

    from pinax.review import list_review_items, record_decisions

    project_root = Path(os.environ.get("PINAX_PROJECT_ROOT") or Path.cwd())
    return list_review_items, mo, project_root, record_decisions


@app.cell
def _(mo):
    get_refresh, set_refresh = mo.state(0)
    return get_refresh, set_refresh


@app.cell
def _(get_refresh, list_review_items, mo, project_root):
    get_refresh()
    items = list_review_items(project_root)
    actionable = [
        item
        for item in items
        if item["status"] in {"extracted", "ready", "superseded"}
    ]
    ready_targets = {
        f"{item['doc_id']} @ {item['revision']}": (
            item["doc_id"],
            item["revision"],
        )
        for item in items
        if item["status"] == "ready"
    }
    summary = mo.md(
        f"**{len(actionable)} revision(s)** awaiting or holding review; "
        f"**{len(ready_targets)}** ready target(s) available."
        if items
        else "**No extracted revisions yet.** Approve in Gate 1, then run "
        "`uv run pinax extract`."
    )
    return actionable, items, ready_targets, summary


@app.cell
def _(actionable, mo, ready_targets, summary):
    table, action, target, submit = None, None, None, None
    if actionable:
        table = mo.ui.table(actionable, selection="multi")
        action = mo.ui.dropdown(options=["ready", "superseded"], value="ready")
        target = mo.ui.dropdown(
            options=ready_targets,
            value=next(iter(ready_targets), None),
            label="supersede target (ready revision)",
        )
        submit = mo.ui.run_button(label="record review")
        body = mo.vstack(
            [summary, table, mo.hstack([action, target, submit], justify="start")]
        )
    else:
        body = summary
    body
    return action, submit, table, target


@app.cell
def _(action, mo, project_root, record_decisions, set_refresh, submit, table, target):
    outcome = "Select rows, choose an action (and target for superseded), then press the button."
    if submit is not None and submit.value and table is not None and table.value:
        selected = [
            {
                "doc_id": row["doc_id"],
                "revision": row["revision"],
                "action": action.value,
                "target_doc_id": (target.value or ("", ""))[0]
                if action.value == "superseded"
                else "",
                "target_revision": (target.value or ("", ""))[1]
                if action.value == "superseded"
                else "",
            }
            for row in table.value
        ]
        try:
            appended = record_decisions(project_root, selected)
            outcome = f"Recorded {appended} review event(s); view will refresh."
            set_refresh(lambda value: value + 1)
        except Exception as exc:
            outcome = f"Rejected: {exc}"
    mo.md(outcome)
    return


if __name__ == "__main__":
    app.run()
