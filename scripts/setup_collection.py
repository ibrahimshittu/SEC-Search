#!/usr/bin/env python3
"""Script to initialize Qdrant collection for SEC 8-K filings."""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import typer

from src.vectorstore.collection import (
    create_collection,
    delete_collection,
    get_qdrant_client,
)

app = typer.Typer(help="Qdrant collection management for SEC 8-K search")


@app.command()
def create(
    collection_name: str = typer.Option(
        None, "--name", "-n", help="Collection name (defaults to settings)"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Delete existing collection first"
    ),
) -> None:
    """Create the Qdrant collection with required schema."""
    client = get_qdrant_client()

    if force and collection_name:
        delete_collection(client, collection_name)
    elif force:
        delete_collection(client)

    if collection_name:
        create_collection(client, collection_name)
    else:
        create_collection(client)

    typer.echo("Collection setup complete!")


@app.command()
def delete(
    collection_name: str = typer.Option(
        None, "--name", "-n", help="Collection name (defaults to settings)"
    ),
    confirm: bool = typer.Option(
        False, "--yes", "-y", help="Skip confirmation prompt"
    ),
) -> None:
    """Delete the Qdrant collection."""
    if not confirm:
        typer.confirm("Are you sure you want to delete the collection?", abort=True)

    client = get_qdrant_client()
    delete_collection(client, collection_name)
    typer.echo("Collection deleted!")


@app.command()
def info(
    collection_name: str = typer.Option(
        None, "--name", "-n", help="Collection name (defaults to settings)"
    ),
) -> None:
    """Show collection information."""
    from src.config import get_settings

    settings = get_settings()
    name = collection_name or settings.collection_name
    client = get_qdrant_client()

    if not client.collection_exists(name):
        typer.echo(f"Collection '{name}' does not exist")
        raise typer.Exit(1)

    info = client.get_collection(name)
    typer.echo(f"Collection: {name}")
    typer.echo(f"Points count: {info.points_count}")
    typer.echo(f"Vectors count: {info.vectors_count}")
    typer.echo(f"Status: {info.status}")


def main() -> None:
    """Entry point for the script."""
    app()


if __name__ == "__main__":
    main()
