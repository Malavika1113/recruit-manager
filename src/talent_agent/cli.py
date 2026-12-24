"""Command-line interface: `talent-agent --help`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

app = typer.Typer(
    help="Talentenza (talent-agent): evidence-based resume screening with LangGraph + RAG.",
    no_args_is_help=True,
)
console = Console(stderr=True)


@app.command("init-db")
def init_db() -> None:
    """Create the pgvector extension, tables and indexes (idempotent)."""
    from talent_agent.services import get_container

    c = get_container()
    console.print(f"[green]Storage ready[/green] ({c.settings.storage_backend}).")


@app.command("reset-index")
def reset_index(yes: bool = typer.Option(False, "--yes", help="Skip confirmation.")) -> None:
    """Drop all indexed candidates and chunks (e.g. after changing the embedding model)."""
    if not yes:
        typer.confirm("This deletes every indexed resume and candidate result. Continue?", abort=True)
    from talent_agent.services import get_container

    get_container().store.reset_index()
    console.print("[yellow]Resume index reset.[/yellow]")


@app.command()
def parse(path: Path) -> None:
    """Run document intelligence only (no LLM) on one resume and print sections, contacts and chunks."""
    from talent_agent.ingestion import parse_resume

    parsed = parse_resume(path.name, path.read_bytes())
    console.print(f"[bold]{parsed.filename}[/bold]: {parsed.page_count} page(s), {len(parsed.text)} chars")
    console.print("Contacts:", parsed.contacts)
    table = Table("section", "chars")
    for name, text in parsed.sections.items():
        table.add_row(name, str(len(text)))
    console.print(table)
    console.print(f"{len(parsed.chunks)} chunks")
    for w in parsed.warnings:
        console.print(f"[yellow]warning:[/yellow] {w}")


@app.command()
def evaluate(
    job: Path = typer.Option(..., "--job", "-j", help="Job description file (.txt/.md)."),
    resumes: list[Path] = typer.Option(..., "--resumes", "-r", help="Resume files or folders."),
    output: Path | None = typer.Option(None, "--output", "-o", help="Write the report (.md or .json)."),
) -> None:
    """Run the full evaluation workflow and print the report."""
    from talent_agent.services import get_container

    svc = get_container().evaluations
    inputs = svc.resumes_from_paths(resumes)
    console.print(f"Evaluating {len(inputs)} resume(s) against {job.name} ...")

    def progress(node: str, update: dict) -> None:
        detail = ""
        if node == "parse_job" and "job" in update:
            detail = f"{len(update['job'].requirements)} requirements"
        elif node == "ingest_resume" and update.get("candidates"):
            detail = update["candidates"][0].profile.full_name
        elif node == "assess_candidate" and update.get("assessments"):
            a = update["assessments"][0]
            detail = f"{a.candidate_name}: {a.score:.0f}"
        for err in update.get("errors", []):
            console.print(f"  [red]error[/red] {err}")
        console.print(f"  [cyan]✓ {node}[/cyan] {detail}")

    from talent_agent.llm.analyst import LLMUnavailableError
    from talent_agent.services.report import render_markdown

    try:
        report = svc.run(job.read_text(encoding="utf-8"), inputs, on_progress=progress)
    except LLMUnavailableError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        console.print(
            "Tip: in VS Code, ask GitHub Copilot (Agent mode) or Claude Code to run the talent-agent MCP "
            "tool evaluate_candidates. Your assistant's model will do the reasoning. See README: "
            '"Using it without an API key".'
        )
        raise typer.Exit(2) from exc
    md = render_markdown(report)
    if output:
        output.write_text(
            report.model_dump_json(indent=2) if output.suffix == ".json" else md, encoding="utf-8"
        )
        console.print(f"[green]Report written to {output}[/green]")
    Console().print(Markdown(md))


@app.command("check-titles")
def check_titles(
    report: Path = typer.Argument(..., help="A saved report.json, e.g. reports/<role>/report.json."),
    pairs: Path = typer.Argument(..., help="The pairs file, e.g. sample_data/title_fairness/.../pairs.json."),
    max_gap: float | None = typer.Option(
        None, "--max-gap", help="Allowed score difference (default: from the file)."
    ),
) -> None:
    """Title fairness check: the same work under different job titles should score about the same.

    Reads a report that was already produced; calls no AI. Exit code 1 if any pair fails."""
    from talent_agent.domain.schemas import EvaluationReport
    from talent_agent.matching.title_check import TitleCheckConfig, check_title_pairs

    data = EvaluationReport.model_validate_json(report.read_text(encoding="utf-8"))
    config = TitleCheckConfig.model_validate_json(pairs.read_text(encoding="utf-8"))
    if max_gap is not None:
        config.max_score_gap = max_gap
    results = check_title_pairs(data.comparison.ranking, config)

    table = Table(title=f"Title fairness check (allowed gap: {config.max_score_gap:g} points)")
    for column in ("Titles", "Scores", "Gap", "Recommendations", "Requirements that differ", "Result"):
        table.add_column(column)
    for r in results:
        titles = " vs ".join(r.pair.titles) or f"{r.pair.a} vs {r.pair.b}"
        if r.missing:
            table.add_row(
                titles, "-", "-", "-", "-", f"[red]FAIL[/red] not in report: {', '.join(r.missing)}"
            )
            continue
        table.add_row(
            titles,
            f"{r.score_a:.1f} / {r.score_b:.1f}",
            f"{r.gap:g}",
            f"{r.recommendation_a} / {r.recommendation_b}",
            ", ".join(r.differing_requirements) or "none",
            "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]",
        )
    Console().print(table)
    raise typer.Exit(0 if all(r.passed for r in results) else 1)


@app.command("check-semantics")
def check_semantics_command(
    report: Path = typer.Argument(..., help="A saved report.json, e.g. reports/<role>/report.json."),
    expectations: Path = typer.Argument(..., help="The file that says which order to expect."),
) -> None:
    """Meaning check: doing the work must score above only mentioning it.

    Reads a report that was already produced; calls no AI. Exit code 1 if the check fails."""
    from talent_agent.domain.levels import level_label
    from talent_agent.domain.schemas import EvaluationReport
    from talent_agent.matching.semantic_check import SemanticCheckConfig, check_semantics

    data = EvaluationReport.model_validate_json(report.read_text(encoding="utf-8"))
    config = SemanticCheckConfig.model_validate_json(expectations.read_text(encoding="utf-8"))
    try:
        requirement, results = check_semantics(data, config)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from None

    table = Table(title=f"Meaning check: {requirement.id} {requirement.description}")
    for column in ("Resume line", "Expected", "Level given", "Score", "Result"):
        table.add_column(column)
    for r in results:
        table.add_row(
            r.step.label,
            str(r.step.expected_level),
            level_label(r.level) or "-",
            "-" if r.score is None else f"{r.score:.1f}",
            f"[red]FAIL[/red] {'; '.join(r.problems)}" if r.problems else "[green]PASS[/green]",
        )
    Console().print(table)
    raise typer.Exit(1 if any(r.problems for r in results) else 0)


@app.command()
def search(query: str, k: int = 8) -> None:
    """Hybrid semantic search over all indexed resumes."""
    from talent_agent.services import get_container

    hits = get_container().evaluations.search(query, k)
    print(json.dumps([h.model_dump() for h in hits], indent=2))


@app.command()
def api() -> None:
    """Start the FastAPI server."""
    from talent_agent.api.main import run

    run()


@app.command()
def ui() -> None:
    """Start the Streamlit UI (expects the API to be running)."""
    script = Path(__file__).parent / "ui" / "streamlit_app.py"
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(script)]))


@app.command()
def mcp(
    transport: str = typer.Option("stdio", help="stdio | http"),
    host: str = typer.Option("127.0.0.1", help="HTTP bind address."),
    port: int = typer.Option(8765, help="HTTP port."),
    allow_dir: str | None = typer.Option(None, help="HTTP only: directory resume_paths may read from."),
) -> None:
    """Start the MCP server for Claude, ChatGPT and GitHub Copilot."""
    from talent_agent.mcp_server.server import run

    run("stdio" if transport == "stdio" else "http", host, port, allow_dir)


if __name__ == "__main__":
    app()
