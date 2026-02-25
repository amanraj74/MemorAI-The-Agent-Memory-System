"""
Interactive CLI Chat Interface
===============================
Beautiful terminal chat with the memory-augmented AI assistant.

Features:
  - Streaming responses (token by token)
  - Debug commands: /memories, /debug, /reset, /stats, /help
  - Session persistence across restarts
  - Rich text formatting with color and panels

Usage:
    python cli.py
    python cli.py --session my_session
"""

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from memory_system.core.orchestrator import ConversationOrchestrator
from memory_system.models.memory import MemorySlot


console = Console()


def print_banner():
    """Display the welcome banner."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║          🧠  LONG-FORM MEMORY SYSTEM  🧠                   ║
║    ─────────────────────────────────────────                 ║
║    AI Assistant with Persistent Memory Recall               ║
║    Remembers your preferences across 1,000+ turns           ║
║                                                             ║
║    Commands:                                                ║
║      /memories  — Show all stored memories                  ║
║      /debug     — Toggle debug mode                         ║
║      /stats     — Show session statistics                   ║
║      /reset     — Reset session and clear memories          ║
║      /help      — Show this help message                    ║
║      /quit      — Exit the chat                             ║
╚══════════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")


def print_memories(memories: list[MemorySlot]):
    """Display memories in a formatted table."""
    if not memories:
        console.print("  [dim]No memories stored yet.[/dim]\n")
        return

    table = Table(title="🧠 Stored Memories", show_header=True, header_style="bold magenta")
    table.add_column("Type", style="cyan", width=12)
    table.add_column("Key", style="green", width=24)
    table.add_column("Value", style="white", width=30)
    table.add_column("Origin", style="dim", width=8, justify="center")
    table.add_column("Updated", style="dim", width=8, justify="center")
    table.add_column("Conf", style="yellow", width=6, justify="center")

    for mem in memories:
        table.add_row(
            mem.type.value,
            mem.key,
            mem.value,
            str(mem.origin_turn),
            str(mem.last_updated_turn),
            f"{mem.confidence:.2f}",
        )

    console.print(table)
    console.print()


def print_stats(orch: ConversationOrchestrator):
    """Display session statistics."""
    console.print(Panel(
        f"[bold]Session:[/bold] {orch.session_id}\n"
        f"[bold]Turn:[/bold] {orch.turn_number}\n"
        f"[bold]Memories:[/bold] {orch.get_memory_count()}",
        title="📊 Session Stats",
        border_style="blue",
    ))


def run_chat(session_id: str = "default"):
    """Main chat loop."""
    print_banner()

    # Initialize orchestrator
    try:
        orch = ConversationOrchestrator(session_id=session_id)
        console.print(f"  [dim]Session: {session_id} | Turn: {orch.turn_number}[/dim]\n")
    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        console.print("[dim]Create a .env file with your GROQ_API_KEY.[/dim]")
        sys.exit(1)

    debug_mode = False

    while True:
        try:
            # Get user input
            console.print("[bold green]You:[/bold green] ", end="")
            user_input = input().strip()

            if not user_input:
                continue

            # ── Handle commands ──
            if user_input.lower() == "/quit":
                console.print("\n[dim]Goodbye! Your memories are saved. 👋[/dim]")
                break

            elif user_input.lower() == "/memories":
                print_memories(orch.get_all_memories())
                continue

            elif user_input.lower() == "/debug":
                debug_mode = not debug_mode
                state = "ON" if debug_mode else "OFF"
                console.print(f"  [dim]Debug mode: {state}[/dim]\n")
                continue

            elif user_input.lower() == "/stats":
                print_stats(orch)
                continue

            elif user_input.lower() == "/reset":
                orch.reset_session()
                console.print("  [dim]Session reset. All memories cleared.[/dim]\n")
                continue

            elif user_input.lower() == "/help":
                print_banner()
                continue

            # ── Process the turn ──
            if debug_mode:
                # Show extraction results before response
                from memory_system.core.extractor import extract_memories
                from memory_system.core.retriever import retrieve_relevant_memories

                extracted = extract_memories(user_input, orch.turn_number + 1)
                if extracted:
                    console.print(f"  [dim]📝 Extracted: {[f'{s.key}={s.value}' for s in extracted]}[/dim]")

            # Stream response
            console.print("[bold blue]Assistant:[/bold blue] ", end="")
            full_response = []
            for chunk in orch.process_turn_stream(user_input):
                console.print(chunk, end="", highlight=False)
                full_response.append(chunk)
            console.print()  # Newline after streaming

            if debug_mode:
                # Show what memories were retrieved
                from memory_system.core.retriever import retrieve_relevant_memories
                from memory_system.core.storage import MemoryStorage

                storage = MemoryStorage(session_id=session_id)
                relevant = retrieve_relevant_memories(
                    user_input, storage, orch.turn_number
                )
                if relevant:
                    console.print(f"  [dim]🔍 Retrieved: {[f'{s.key}={s.value}' for s in relevant]}[/dim]")
                console.print(f"  [dim]📊 Turn: {orch.turn_number} | Memories: {orch.get_memory_count()}[/dim]")

            console.print()  # Extra spacing

        except KeyboardInterrupt:
            console.print("\n\n[dim]Goodbye! Your memories are saved. 👋[/dim]")
            break
        except EOFError:
            break
        except Exception as e:
            console.print(f"\n[bold red]Error:[/bold red] {e}\n")


def main():
    """Entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Long-Form Memory System — Interactive Chat"
    )
    parser.add_argument(
        "--session", "-s",
        type=str,
        default="default",
        help="Session ID for memory isolation (default: 'default')",
    )
    args = parser.parse_args()
    run_chat(session_id=args.session)


if __name__ == "__main__":
    main()
