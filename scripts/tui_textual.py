"""Minimal Textual control for the terminal benchmark. Only use synthetic history."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Input, Label, Markdown


class BenchChat(App):
    BINDINGS = [
        Binding("ctrl+home", "oldest", priority=True),
        Binding("ctrl+end", "latest", priority=True),
        Binding("pageup", "page_up", priority=True),
        Binding("pagedown", "page_down", priority=True),
    ]
    CSS = """
    #header, #status { height: 1; width: 100%; background: $surface; padding: 0 1; }
    VerticalScroll { padding: 0 1; scrollbar-size: 1 1; }
    .role { text-style: bold; color: $accent; margin-top: 1; }
    Markdown { padding: 0; }
    Horizontal { height: 1; padding: 0 1; }
    Input, Input:focus { border: none; padding: 0; height: 1; width: 1fr; }
    """

    def __init__(self, endpoint: str, history: list[dict[str, str]]) -> None:
        super().__init__()
        self.endpoint = endpoint.rstrip("/")
        self.messages = history
        self.transcript = VerticalScroll()
        self.status = Label("Ready", id="status")
        self.prompt = Input(placeholder="Message…")
        self.streaming = False

    def compose(self) -> ComposeResult:
        yield Label("drove chat", id="header")
        with self.transcript:
            for message in self.messages:
                if message["role"] == "user":
                    yield Label("› You", classes="role")
                    yield Label(message["content"], markup=False)
                else:
                    yield Label("● Assistant", classes="role")
                    yield Markdown(message["content"], open_links=False)
        yield self.status
        with Horizontal():
            yield Label("❯ ")
            yield self.prompt

    def on_mount(self) -> None:
        self.prompt.focus()
        self.action_latest()

    def action_oldest(self) -> None:
        self.transcript.scroll_home(animate=False)

    def action_latest(self) -> None:
        self.transcript.anchor()

    def action_page_up(self) -> None:
        self.transcript.scroll_page_up(animate=False)

    def action_page_down(self) -> None:
        self.transcript.scroll_page_down(animate=False)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self.streaming or not event.value:
            return
        self.streaming = True
        self.prompt.clear()
        self.status.update("Replying")
        self.reply(event.value)

    @work
    async def reply(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        body = Markdown(open_links=False)
        await self.transcript.mount(
            Label("› You", classes="role"),
            Label(text, markup=False),
            Label("● Assistant", classes="role"),
            body,
        )
        self.action_latest()
        stream = Markdown.get_stream(body)
        chunks = []
        request = {"model": "bench", "messages": self.messages, "stream": True}
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
                async with client.stream(
                    "POST", f"{self.endpoint}/v1/chat/completions", json=request
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        for choice in json.loads(data)["choices"]:
                            if chunk := choice["delta"].get("content"):
                                chunks.append(chunk)
                                await stream.write(chunk)
        finally:
            await stream.stop()
        self.messages.append({"role": "assistant", "content": "".join(chunks)})
        self.status.update("Ready")
        self.streaming = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--history", required=True, type=Path)
    args = parser.parse_args()
    url = urlsplit(args.endpoint)
    if url.scheme != "http" or url.hostname != "127.0.0.1":
        parser.error("Use an http://127.0.0.1 benchmark endpoint")
    BenchChat(args.endpoint, json.loads(args.history.read_text(encoding="utf-8"))).run()
