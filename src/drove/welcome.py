"""Shared terminal welcome screen for chat and observe."""

from textual.containers import Vertical
from textual.widgets import Label

from drove.logo import Pose, animation, choose_style, logo_frame


class Welcome(Vertical):
    """Animate the welcome logo once, leaving room for instructions and controls."""

    _style_name: str | None = None
    _started = False

    def on_show(self) -> None:
        if self._started:
            return
        self._started = True
        self._style_name = choose_style()
        self._poses = iter(
            animation(self._style_name) if self._style_name and not self.app.is_headless else ()
        )
        self._advance_logo()

    def _advance_logo(self) -> None:
        self._pose = next(self._poses, Pose())
        self._draw_logo()
        if self._pose.ms:
            self.set_timer(self._pose.ms / 1000, self._advance_logo)

    def on_resize(self) -> None:
        self._draw_logo()

    def _draw_logo(self) -> None:
        if not self._style_name:
            return
        label = self.query_one("#welcome-logo", Label)
        art = logo_frame(self._style_name, self.content_size.width, self._pose)
        label.display = bool(art) and self.content_size.height >= 15
        if label.display:
            label.update(art)
