"""Command line interface."""

import asyncio
import json
import logging
from enum import StrEnum
from typing import Annotated

import typer
import uvicorn

from tastelens.bootstrap import build_ledger, build_llm
from tastelens.config import get_settings
from tastelens.data.download import download_dataset
from tastelens.data.prepare import SplitConfig, prepare_dataset
from tastelens.data.store import DatasetMissingError, ProcessedData
from tastelens.evaluation.experiment import (
    FINAL_RIVALS,
    FINAL_SYSTEM,
    REFERENCE,
    TAIL_DEFINITION,
    build_systems,
    popular_games,
)
from tastelens.evaluation.report import RunInfo, build_report, to_markdown, write_report
from tastelens.evaluation.runner import SystemResult
from tastelens.evaluation.runner import evaluate as evaluate_system
from tastelens.evaluation.stats import wilson_interval
from tastelens.evaluation.tuning import tune_fusion
from tastelens.feedback import FeedbackStore
from tastelens.llm.base import LLMError

app = typer.Typer(help="TasteLens: taste profiles and game recommendations.", no_args_is_help=True)


class Split(StrEnum):
    """Evaluation splits."""

    DEV = "dev"
    TEST = "test"


@app.callback()
def configure() -> None:
    """Set up logging for every command."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)


@app.command()
def data() -> None:
    """Download the dataset, then clean and split it."""
    settings = get_settings()
    download_dataset(settings.raw_dir)
    manifest = prepare_dataset(settings.raw_dir, settings.processed_dir, SplitConfig())
    typer.echo(json.dumps(manifest["counts"], indent=2))


@app.command()
def tune() -> None:
    """Search retrieval weights on the dev split and save every trial."""
    settings = get_settings()
    source = ProcessedData(settings.processed_dir)
    likes = source.train_likes()
    trials = asyncio.run(
        tune_fusion(source.catalogue(), likes, source.eval_users("dev"), popular_games(likes))
    )
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path = settings.reports_dir / "tuning.json"
    path.write_text(json.dumps([trial.as_dict() for trial in trials], indent=2) + "\n")
    for trial in trials:
        typer.echo(
            f"ndcg={trial.ndcg:.4f} recall={trial.recall:.4f} tail={trial.tail_recall:.4f} "
            f"content={trial.weights.content} popularity={trial.weights.popularity}"
        )


@app.command()
def evaluate(
    split: Annotated[Split, typer.Option(help="Use dev while iterating.")] = Split.DEV,
    users: Annotated[int | None, typer.Option(min=2, help="First N users. Default: all.")] = None,
    llm: Annotated[bool, typer.Option(help="Include LLM systems, which cost money.")] = False,
) -> None:
    """Compare all systems on the same users and write a report."""
    settings = get_settings()
    client = build_llm(settings, use_cache=True) if llm else None
    if llm and client is None:
        raise typer.BadParameter("Set OPENAI_API_KEY in .env to use --llm")
    try:
        source = ProcessedData(settings.processed_dir)
        likes = source.train_likes()
        selected = source.eval_users(split.value)[:users]
        systems = build_systems(
            source.catalogue(), likes, client, candidate_pool=settings.candidate_pool
        )
        manifest = source.manifest()
    except DatasetMissingError as error:
        raise typer.BadParameter(str(error)) from error

    ledger = build_ledger(settings)
    spent_before = ledger.spent_usd()

    async def run_all() -> list[SystemResult]:
        popular = popular_games(likes)
        return [await evaluate_system(n, s, selected, popular) for n, s in systems.items()]

    try:
        results = asyncio.run(run_all())
    except* LLMError as errors:
        typer.echo(f"Evaluation stopped: {errors.exceptions[0]}", err=True)
        typer.echo("Finished calls are cached, so a new run continues from here.", err=True)
        raise typer.Exit(1) from errors

    info = RunInfo(
        split=split.value,
        users=len(selected),
        reference=REFERENCE,
        tail_definition=TAIL_DEFINITION,
        llm_model=settings.llm_model if client else None,
        reasoning_effort=settings.reasoning_effort if client else None,
        cost_usd=ledger.spent_usd() - spent_before,
        dataset=manifest,
    )
    report = build_report(info, results, FINAL_SYSTEM, FINAL_RIVALS)
    name = f"{split.value}-{len(selected)}-{'llm' if client else 'baselines'}"
    path = write_report(report, settings.reports_dir, name)
    typer.echo(to_markdown(report))
    typer.echo(f"Saved {path}")


@app.command()
def budget() -> None:
    """Show how much of the spending cap has been used."""
    settings = get_settings()
    typer.echo(f"${build_ledger(settings).spent_usd():.4f} of ${settings.budget_usd:.2f} used")


@app.command()
def feedback() -> None:
    """Summarise ratings from real users of the demo."""
    counts = FeedbackStore(get_settings().state_dir / "feedback.sqlite3").counts()
    if not counts:
        typer.echo("No feedback yet")
    for count in counts:
        share = wilson_interval(count.helpful, count.total)
        typer.echo(
            f"{'LLM' if count.used_llm else 'No LLM'}: {count.helpful}/{count.total} helpful "
            f"({share.value:.0%}, 95% CI {share.low:.0%} to {share.high:.0%})"
        )


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option(envvar="PORT")] = 8000,
) -> None:
    """Start the API and web demo."""
    uvicorn.run("tastelens.api.app:create_app", factory=True, host=host, port=port)
