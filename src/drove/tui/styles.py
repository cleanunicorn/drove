"""Minimalist CLI-native Textual styles for drove chat."""

CSS = """
ChatApp { background: $background; }

/* ── Top status / header bar (1 row, CLI-native) ─────────────────────────── */
#chat-header {
    height: 1;
    padding: 0 1;
    background: $background;
    color: $text-muted;
}
#brand {
    width: 1fr;
    color: $accent;
    text-style: bold;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
#ctx-meter { display: none; width: auto; margin-left: 1; color: $text-muted; }
#ctx-meter.visible { display: block; }
#ctx-meter.warn { color: $warning; }
#permissions-off { width: auto; margin-left: 1; color: $warning; text-style: bold; }
#chat-header Button {
    width: auto;
    min-width: 0;
    height: 1;
    border: none;
    background: transparent;
    color: $text-muted;
    margin-left: 1;
    padding: 0;
}
#chat-header Button:hover, #chat-header Button:focus {
    background: $surface;
    color: $accent;
}

/* ── Conversation & CLI-native welcome ───────────────────────────────────── */
#conversation { height: 1fr; }
#messages {
    height: 1fr;
    padding: 0 1;
    overflow-y: auto;
    overflow-x: hidden;
    scrollbar-size: 1 1;
}
#conversation.empty #messages { display: none; }
#welcome { display: none; height: 1fr; align: left bottom; padding: 1 2; }
#conversation.empty #welcome { display: block; }
#welcome-content { width: 100%; max-width: 76; height: auto; }
#welcome-title { text-style: bold; color: $accent; }
#welcome-meta { color: $text-muted; width: 100%; text-wrap: nowrap; text-overflow: ellipsis; }
#welcome-description { color: $text-muted; margin-bottom: 1; width: 100%; }
#welcome-actions { height: auto; }
#welcome-actions Button {
    width: auto;
    min-width: 0;
    height: 1;
    border: none;
    margin-right: 2;
    padding: 0;
    background: transparent;
    color: $text-muted;
}
#welcome-actions Button:hover, #welcome-actions Button:focus {
    background: $surface;
    color: $accent;
}

/* ── Minimalist CLI-native transcript items ──────────────────────────────── */
.message {
    margin: 0 0 1 0;
    padding: 0;
    border-left: none;
    width: 100%;
    height: auto;
}
.message:focus {
    background: $surface;
}
.message-header {
    text-style: bold;
    margin: 0;
}
.user .message-header { color: $accent; }
.assistant .message-header { color: $success; }
.error {
    padding: 0 0 0 1;
    border-left: solid $error;
}
.error .message-header { color: $error; }
.system-note {
    margin: 0 0 1 0;
    padding: 0 0 0 1;
    border-left: solid $panel;
}
.system-note .message-header { display: none; }
.queued { color: $text-muted; }
.queued .message-header { color: $text-muted; }
.queued Label { color: $text-muted; }
.queued Button, #resume-queue {
    min-width: 0;
    height: 1;
    border: none;
    background: transparent;
    color: $warning;
    padding: 0;
}
.queued Button:hover, #resume-queue:hover { color: $accent; background: $surface; }
#resume-queue { display: none; margin: 0 0 0 2; }
#resume-queue.visible { display: block; }

.message-body {
    color: $text;
    width: 1fr;
    padding: 0 0 0 2;
}
.message-body MarkdownListItem MarkdownParagraph { margin: 0; }
.message-body MarkdownHeader { margin: 1 0 0 0; }
.message-body MarkdownFence > Label { padding: 0 1; }
.error .message-body { color: $error; padding: 0; }
.system-note .message-body { color: $text-muted; padding: 0; }

/* ── Thinking & tool call blocks ─────────────────────────────────────────── */
.thinking-section, .tool-call-section {
    margin: 0;
    padding: 0 0 0 2;
    border-top: none;
    background: transparent;
}
.thinking-section CollapsibleTitle { color: $text-muted; text-style: italic; padding: 0; }
.thinking-section Label {
    color: $text-muted;
    text-style: italic;
    width: 1fr;
    padding: 0 0 0 2;
    border-left: solid $panel;
}
.tool-call { height: auto; }
.shell-command { margin: 0 0 1 0; }
.tool-call CollapsibleTitle { padding: 0; color: $text-muted; }
.tool-call.-preparing CollapsibleTitle, .tool-call.-running CollapsibleTitle { color: $accent; }
.tool-call.-pending CollapsibleTitle { color: $warning; }
.tool-call.-done CollapsibleTitle { color: $success; }
.tool-call.-failed CollapsibleTitle { color: $error; }
.tool-call.-denied CollapsibleTitle, .tool-call.-stopped CollapsibleTitle { color: $warning; }
.tool-call-section Label {
    color: $text-muted;
    width: 1fr;
    padding: 0 0 0 2;
    border-left: solid $panel;
}
.tool-output {
    display: none;
    color: $text-muted;
    width: 1fr;
    margin: 0 0 0 2;
    padding: 0 0 0 2;
    border-left: dashed $panel;
}
.tool-call.-streaming .tool-output { display: block; }
/* Expanded, the full output shows above; keep the tail only for progress past the cap. */
.tool-call.-open.-streaming .tool-output { display: none; }
.tool-call.-open.-streaming.-cut .tool-output { display: block; }

/* ── Inline tool approval bar (keeps transcript visible!) ────────────────── */
#approval-slot {
    display: none;
    height: auto;
    max-height: 55%;
    margin: 0 1;
    padding: 0 1;
    background: $surface;
    border-left: tall $warning;
}
#approval-slot.visible { display: block; }
InlineToolApproval {
    height: auto;
    width: 100%;
}
InlineToolApproval:focus {
    background: $surface;
}
#approval-header {
    color: $warning;
    text-style: bold;
    width: 100%;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
InlineToolApproval .message {
    margin: 0;
    padding: 0;
}
#tool-reason {
    color: $warning;
    padding: 0 0 0 1;
    border-left: solid $warning;
}
#tool-scope {
    color: $text-muted;
    margin-bottom: 1;
}
#tool-arguments-scroll {
    height: auto;
    max-height: 7;
    overflow-x: hidden;
    margin: 0;
    padding: 0 0 0 1;
    border-left: solid $panel;
}
#tool-arguments {
    width: 1fr;
    color: $text;
}
#approval-actions {
    height: auto;
    width: 100%;
    margin-top: 0;
}
#approval-actions Button {
    width: auto;
    min-width: 0;
    height: 1;
    border: none;
    margin: 0 1 0 0;
    padding: 0;
    background: $panel;
    color: $text;
}
#approval-actions Button#allow-once { color: $success; text-style: bold; }
#approval-actions Button#deny-once { color: $error; }
#approval-actions Button:hover, #approval-actions Button:focus {
    background: $boost;
    color: $accent;
}

ProjectContextPrompt {
    height: auto;
    width: 100%;
}
ProjectContextPrompt .message {
    margin: 0;
    padding: 0;
}
#project-context-header {
    color: $warning;
    text-style: bold;
    width: 100%;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
#project-context-reason { color: $text-muted; }
#project-context-actions {
    height: auto;
    width: 100%;
}
#project-context-actions Button {
    width: auto;
    min-width: 0;
    height: 1;
    border: none;
    margin: 0 1 0 0;
    padding: 0;
    background: $panel;
    color: $text;
}
#project-context-actions Button#load-once { color: $success; text-style: bold; }
#project-context-actions Button:hover, #project-context-actions Button:focus {
    background: $boost;
    color: $accent;
}

/* ── Autocomplete, status, CLI composer, and single-line guidance ────────── */
#autocomplete {
    display: none;
    height: auto;
    max-height: 6;
    margin: 0 1;
    background: $surface;
    border-left: solid $accent;
}
#autocomplete.visible { display: block; }

#find-bar {
    display: none;
    height: 1;
    padding: 0 1;
}
#find-bar.visible { display: block; }
#find-glyph { width: auto; color: $accent; }
#find-input {
    width: 1fr;
    height: 1;
    border: none;
    padding: 0;
    background: $background;
}
#find-count { width: auto; margin-left: 1; color: $text-muted; }
#find-count.-empty { color: $warning; }
.message.find-current { background: $warning 15%; }

#status-bar {
    display: none;
    height: 1;
    padding: 0 1;
    color: $text-muted;
}
#status-bar.visible { display: block; }
#activity-label { width: auto; margin-right: 1; color: $accent; }
#status-label { width: 1fr; text-overflow: ellipsis; text-wrap: nowrap; }

#input-bar { height: auto; padding: 0 1; }
#attachments { height: 1; display: none; }
#attachments.visible { display: block; }
.attachment-chip {
    min-width: 0;
    height: 1;
    border: none;
    background: transparent;
    color: $accent;
    padding: 0;
    margin: 0 1 0 0;
}
.attachment-chip:hover, .attachment-chip:focus { color: $text; background: $surface; }
#composer {
    height: auto;
    border-top: solid $panel;
}
#composer:focus-within { border-top: solid $accent; }
#composer.generating { border-top: solid $warning; }
#prompt-glyph {
    width: 2;
    height: 1;
    color: $accent;
    text-style: bold;
}
#composer.generating #prompt-glyph { color: $warning; }
#user-input {
    width: 1fr;
    height: auto;
    min-height: 1;
    max-height: 6;
    border: none;
    background: $background;
    padding: 0;
}
#send-message, #stop-reply {
    width: 6;
    min-width: 6;
    height: 1;
    border: none;
    background: transparent;
    padding: 0;
}
#send-message { color: $text-muted; }
#send-message:hover, #send-message:focus { color: $accent; }
#stop-reply { display: none; color: $error; text-style: bold; }
#composer.generating #send-message { display: none; }
#composer.generating #stop-reply { display: block; }

#guidance { height: 1; padding: 0 1; }
#guidance-label { width: 1fr; color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis; }
#dismiss-tip {
    width: 3;
    min-width: 3;
    height: 1;
    border: none;
    background: transparent;
    color: $text-muted;
}

/* ── Responsive rules for compact terminals ──────────────────────────────── */
ChatApp.narrow #change-model, ChatApp.narrow #open-sessions {
    display: none;
}
ChatApp.narrow #welcome-actions { layout: vertical; }
ChatApp.narrow #welcome-actions Button { margin: 0; }
ChatApp.short #welcome-description, ChatApp.short #welcome-meta { display: none; }
ChatApp.short #user-input { max-height: 4; }
ChatApp.short #tool-arguments-scroll { max-height: 4; }

/* ── Unified CLI-native modals ───────────────────────────────────────────── */
ChatDetails, CodePicker, DiffViewer, SessionPicker, RenameSession, HistorySearch,
LegacySessionConfirmation, ToolConfirmationModal {
    align: center middle;
}
#details-dialog {
    width: 92%;
    max-width: 140;
    height: 15;
    max-height: 85%;
    background: $surface;
    border: round $panel;
    padding: 0 1;
}
#details-title { text-style: bold; color: $accent; }
#details-scroll { height: 1fr; overflow-x: hidden; }
#details-content { width: 100%; }
#close-details { height: 1; min-width: 0; border: none; margin-top: 1; background: transparent; }

#diff-dialog {
    width: 95%;
    max-width: 220;
    height: 85%;
    background: $surface;
    border: round $panel;
    padding: 0 1;
}
#diff-title { text-style: bold; color: $accent; }
#diff-scroll { height: 1fr; }
#diff-content { width: auto; min-width: 100%; }
#close-diff { height: 1; min-width: 0; border: none; margin-top: 1; background: transparent; }

#code-dialog {
    width: 92%;
    max-width: 160;
    height: 65%;
    background: $surface;
    border: round $accent;
    padding: 0 1;
}
#code-title { text-style: bold; color: $accent; }
#code-table { height: 1fr; }
#code-hint { color: $text-muted; }

/* The theme picker leaves the chat undimmed so the highlighted theme previews live. */
ThemePicker { align: right top; background: transparent; }
#theme-dialog {
    width: 38;
    max-width: 50%;
    height: auto;
    max-height: 90%;
    margin: 1 1 0 0;
    background: $surface;
    border: round $accent;
    padding: 0 1;
}
#theme-title { text-style: bold; color: $accent; }
#theme-list { height: auto; max-height: 24; border: none; padding: 0; }
#theme-hint { color: $text-muted; }

#session-dialog {
    width: 92%;
    max-width: 180;
    height: 75%;
    max-height: 85%;
    background: $surface;
    border: round $accent;
    padding: 0 1;
}
#session-dialog Label.title {
    text-style: bold;
    color: $accent;
}
#session-search {
    border: none;
    border-bottom: solid $panel;
    background: $surface;
    padding: 0;
    height: 2;
}
#session-table { height: 1fr; }
#session-hint {
    width: 100%;
    color: $text-muted;
    height: 1;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}

#rename-session-dialog {
    width: 90%;
    max-width: 110;
    height: 5;
    background: $surface;
    border: round $accent;
    padding: 0 1;
}
#rename-session-dialog .title { height: 1; text-style: bold; color: $accent; }
#rename-session-input { border: none; background: $panel; padding: 0; height: 1; }
#rename-session-hint { color: $text-muted; height: 1; }

#history-dialog {
    width: 92%;
    max-width: 160;
    height: 60%;
    max-height: 24;
    background: $surface;
    border: round $accent;
    padding: 0 1;
}
#history-search {
    border: none;
    border-bottom: solid $panel;
    background: $surface;
    padding: 0;
    height: 2;
}
#history-list { height: 1fr; border: none; background: $surface; padding: 0; }
#history-hint { color: $text-muted; height: 1; text-wrap: nowrap; text-overflow: ellipsis; }

#legacy-session-dialog {
    width: 90%;
    max-width: 120;
    height: 70%;
    max-height: 16;
    background: $surface;
    border: round $accent;
    padding: 0 1;
}
#legacy-session-dialog .title { height: 1; text-style: bold; color: $accent; }
#legacy-session-explanation { height: 1fr; }
#legacy-session-actions { height: 1; }
#legacy-session-actions Button {
    width: auto;
    min-width: 0;
    height: 1;
    border: none;
    margin-right: 2;
    background: transparent;
}

/* Standalone modal wrapper (kept for isolated modal callers) */
#tool-dialog {
    width: 92%;
    max-width: 140;
    height: auto;
    max-height: 85%;
    background: $surface;
    border: round $warning;
    padding: 0 1;
}
#tool-dialog #tool-arguments-scroll {
    height: 1fr;
    max-height: 100%;
}
"""
