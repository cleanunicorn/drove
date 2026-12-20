"""Minimalist CLI-native Textual styles for drove chat."""

CSS = """
ChatApp { background: $background; }

/* ── Top status / header bar (1 row, CLI-native) ─────────────────────────── */
#chat-header {
    height: 1;
    padding: 0 1;
    background: $surface;
    color: $text-muted;
}
#brand {
    width: 1fr;
    color: $foreground;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
#ctx-meter { display: none; width: auto; margin-left: 1; color: $text-muted; }
#ctx-meter.visible { display: block; }
#ctx-meter.warn { color: $text-warning; }
#permissions-off { width: auto; margin-left: 1; color: $text-warning; text-style: bold; }
#chat-header Button {
    text-style: none;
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
    color: $text-accent;
}
/* Focus must survive NO_COLOR (monochrome): add a text style, not only a hue. */
#chat-header Button:focus, #welcome-actions Button:focus { text-style: bold underline; }

/* ── Conversation, side pane & CLI-native welcome ─────────────────────────── */
#session-strip { display: none; height: 1; padding: 0 1; background: $surface; }
#session-strip.visible { display: block; }
ChatApp.pane-on #session-strip, ChatApp.short #session-strip { display: none; }
#session-title { width: 1fr; text-wrap: nowrap; text-overflow: ellipsis; }
#session-rate {
    width: auto; max-width: 60%; margin-left: 1;
    text-wrap: nowrap; text-overflow: ellipsis;
}
ChatApp.narrow #session-rate { display: none; }
#body { height: 1fr; }
#conversation { height: 1fr; width: 1fr; }
/* Side pane (F2, /pane): read-only facts beside the transcript on wide terminals. */
#toggle-pane { display: none; }
ChatApp.wide #toggle-pane { display: block; }
ChatApp.wide #chat-header, ChatApp.wide #messages, ChatApp.wide #input-bar,
ChatApp.wide #session-strip, ChatApp.wide #status-bar { padding: 0 2; }
ChatApp.wide .tool-call { padding-left: 2; }
ChatApp.pane-on #toggle-pane { color: $text-accent; background: $accent 10%; }
#side-pane {
    display: none;
    width: 34;
    background: $surface;
    height: 1fr;
    padding: 0 1;
    border-left: solid $panel;
    scrollbar-size: 1 1;
}
ChatApp.pane-on #side-pane { display: block; }
/* The pane's labelled gauge replaces the header's small meter while it shows. */
ChatApp.pane-on #ctx-meter.visible { display: none; }
#side-pane Label { width: 100%; }
#side-pane .pane-heading { color: $text-muted; margin-top: 1; }
#side-pane .pane-heading.-tight { margin-top: 0; }
#side-pane .pane-heading:hover { color: $text-accent; }
#pane-plan-open { color: $text-muted; }
#pane-plan-open:hover { color: $text-accent; }
#pane-conversation, #pane-metrics { margin-top: 1; }
#pane-location, #pane-context { color: $text-muted; }
#pane-distance { color: $text-muted; }
#pane-distance.-warn { color: $text-warning; }

#pane-notes { margin-top: 1; color: $text-warning; }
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
#welcome-logo { display: none; margin-bottom: 1; }
#welcome-title { text-style: bold; color: $text-accent; }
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
    color: $text-accent;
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
.message:focus > .message-header { text-style: bold reverse; }
.message-header {
    margin: 0;
    width: 100%;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
.message.user { background: $accent 7%; border-left: solid $accent; }
.message.continuation .message-header { display: none; }
.message.has-tools { margin-bottom: 0; }
.message.continuation .message-body { margin-top: 1; }
.message.tool-only .message-body { display: none; }
.turn-summary { width: 100%; height: auto; color: $text-muted; padding-left: 2; }
.user .message-header { color: $text-accent; }
.assistant .message-header { color: $text-success; }
.error {
    padding: 0 0 0 1;
    border-left: solid $error;
}
.error .message-header { color: $text-error; }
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
    color: $text-warning;
    padding: 0;
}
.queued Button:hover, #resume-queue:hover { color: $text-accent; background: $surface; }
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
.error .message-body { color: $text-error; padding: 0; }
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
.tool-call CollapsibleTitle { padding: 0; color: $text-muted; width: 1fr;
    height: 1; text-wrap: nowrap; text-overflow: ellipsis; }
.tool-call CollapsibleTitle:focus { text-style: bold reverse; }
.tool-call-section { padding-bottom: 0; }
.tool-call-section Contents { padding: 0 0 0 2; }
.tool-timing { display: none; color: $text-muted; padding-left: 2; border-left: solid $panel; }
.tool-call.-timed .tool-timing { display: block; }
.tool-call.-preparing CollapsibleTitle, .tool-call.-running CollapsibleTitle {
    color: $text-accent;
}
.tool-call.-pending CollapsibleTitle { color: $text-warning; }
.tool-call.-timed.-open CollapsibleTitle { background: $panel 50%; }
.tool-call.-failed CollapsibleTitle { background: $error 8%; }
.tool-call.-failed.-open CollapsibleTitle { background: $error 14%; }
.tool-call.-denied CollapsibleTitle,
.tool-call.-stopped CollapsibleTitle,
.tool-call.-interrupted CollapsibleTitle { color: $text-warning; }
.tool-call-section Label {
    color: $text;
    width: 1fr;
    padding: 0 0 0 2;
    border-left: solid $panel;
}
.tool-call.-failed .tool-timing, .tool-call.-failed .tool-call-section Label {
    border-left: solid $error 60%;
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
    color: $text-warning;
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
    color: $text-warning;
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
#approval-actions Button#allow-once { color: $text-success; text-style: bold; }
#approval-actions Button#deny-once { color: $text-error; }
#approval-actions Button:hover, #approval-actions Button:focus {
    background: $boost;
    color: $text-accent;
}
#approval-actions Button:focus { text-style: bold underline; }

ProjectContextPrompt {
    height: auto;
    width: 100%;
}
ProjectContextPrompt .message {
    margin: 0;
    padding: 0;
}
#project-context-header {
    color: $text-warning;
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
#project-context-actions Button#load-once { color: $text-success; text-style: bold; }
#project-context-actions Button:hover, #project-context-actions Button:focus {
    background: $boost;
    color: $text-accent;
}
#project-context-actions Button:focus { text-style: bold underline; }

UpdatePrompt {
    height: auto;
    width: 100%;
}
UpdatePrompt .message {
    margin: 0;
    padding: 0;
}
#update-prompt-header {
    color: $text-accent;
    text-style: bold;
    width: 100%;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
#update-prompt-reason { color: $text-muted; }
#update-prompt-actions {
    height: auto;
    width: 100%;
}
#update-prompt-actions Button {
    width: auto;
    min-width: 0;
    height: 1;
    border: none;
    margin: 0 1 0 0;
    padding: 0;
    background: $panel;
    color: $text;
}
#update-prompt-actions Button#upgrade { color: $text-success; text-style: bold; }
#update-prompt-actions Button:hover, #update-prompt-actions Button:focus {
    background: $boost;
    color: $text-accent;
}
#update-prompt-actions Button:focus { text-style: bold underline; }

/* ── Autocomplete, status, CLI composer, and single-line guidance ────────── */
#autocomplete {
    display: none;
    height: auto;
    max-height: 6;
    margin: 0 1;
    background: $surface;
    border-left: solid $accent;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
#autocomplete.visible { display: block; }

#find-bar {
    display: none;
    height: 1;
    padding: 0 1;
}
#find-bar.visible { display: block; }
#find-glyph { width: auto; color: $text-accent; }
#find-input {
    width: 1fr;
    height: 1;
    border: none;
    padding: 0;
    background: $background;
}
#find-count { width: auto; margin-left: 1; color: $text-muted; }
#find-count.-empty { color: $text-warning; }
.message.find-current { background: $warning 15%; }

#status-bar {
    display: none;
    height: 1;
    padding: 0 1;
    color: $text-muted;
}
#status-bar.visible { display: block; }
#status-text { width: 1fr; height: 1; overflow: hidden; }
#activity-pulse { width: 2; color: $text-accent; }
/* Leave room for the elapsed time after long commands. */
#activity-label {
    width: auto;
    max-width: 60%;
    margin-right: 1;
    color: $text-accent;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
#activity-elapsed { width: auto; margin-right: 2; color: $text-muted; }
#status-label { width: 1fr; text-overflow: ellipsis; text-wrap: nowrap; }
/* Reserve space for "↓ new output" plus the button's two surrounding spaces. */
#follow-output {
    display: none;
    width: 14;
    min-width: 0;
    height: 1;
    border: none;
    background: transparent;
    color: $text-accent;
    text-style: bold;
    padding: 0;
    margin-left: 1;
}
#follow-output.visible { display: block; }
#follow-output:hover, #follow-output:focus { background: $surface; text-style: bold underline; }

#input-bar { height: auto; padding: 0 1; }
#attachments { height: 1; display: none; }
#attachments.visible { display: block; }
.attachment-chip {
    min-width: 0;
    height: 1;
    border: none;
    background: transparent;
    color: $text-accent;
    padding: 0;
    margin: 0 1 0 0;
}
.attachment-chip:hover, .attachment-chip:focus { color: $text; background: $surface; }
#composer {
    height: auto;
    border-top: solid $panel;
    background: $surface;
    padding: 0 1;
}
#composer:focus-within { border-top: solid $accent; }
#composer.generating { border-top: solid $warning; }
#prompt-glyph {
    width: 2;
    height: 1;
    color: $text-muted;
}
#composer:focus-within #prompt-glyph { color: $text-accent; text-style: bold; }
#composer.generating #prompt-glyph { color: $text-warning; text-style: bold; }
#user-input {
    width: 1fr;
    height: auto;
    min-height: 1;
    max-height: 6;
    border: none;
    background: $surface;
    padding: 0;
}
#user-input .text-area--placeholder { color: $text-muted; }
#send-message, #stop-reply {
    width: 8;
    min-width: 6;
    height: 1;
    border: none;
    background: transparent;
    padding: 0;
}
#send-message { color: $text-accent; }
#send-message:hover, #send-message:focus { color: $text-accent; }
#send-message:focus, #stop-reply:focus, #dismiss-tip:focus, .attachment-chip:focus,
#resume-queue:focus { text-style: bold underline; }
#stop-reply { display: none; color: $text-error; text-style: bold; }
#composer.generating #send-message { display: none; }
#composer.generating #stop-reply { display: block; }

#review-actions { display: none; height: 1; padding: 0 1; }
ChatApp.pane-on #review-actions.visible { display: block; }
ChatApp.pane-on.short #review-actions.visible { display: none; }
#review-actions Button {
    width: auto; min-width: 0; height: 1; border: none;
    background: transparent; padding: 0; margin-right: 2; color: $text-muted;
    text-style: none;
}
#review-actions Button:hover, #review-actions Button:focus {
    text-style: bold underline; color: $text-accent;
}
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
    height: auto;
    max-height: 85%;
    background: $surface;
    border: round $panel;
    padding: 0 1;
}
#details-title { text-style: bold; color: $text-accent; }
/* Sized to its content, scrolling only past what the screen can show; 55vh leaves the
   title and Close inside the dialog's 85% even on a 16-row terminal. */
#details-scroll { height: auto; max-height: 55vh; overflow-x: hidden; }
#details-content { width: 100%; }
ChatDetails.session-stats #details-dialog { max-width: 36; max-height: 95%; }
ChatDetails.session-stats #details-scroll { max-height: 70vh; scrollbar-size: 1 1; }
#close-details { height: 1; min-width: 0; border: none; margin-top: 1; background: transparent; }

#diff-dialog {
    width: 95%;
    max-width: 220;
    height: 85%;
    background: $surface;
    border: round $panel;
    padding: 0 1;
}
#diff-title { text-style: bold; color: $text-accent; }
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
#code-title { text-style: bold; color: $text-accent; }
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
    color: $text-accent;
}
#session-search {
    border: none;
    border-bottom: solid $panel;
    background: $surface;
    padding: 0;
    height: 2;
}
#session-table { height: 1fr; }
#session-hint.-confirm { height: 2; color: $text-warning; text-style: bold; }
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
#rename-session-dialog .title { height: 1; text-style: bold; color: $text-accent; }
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
#legacy-session-dialog .title { height: 1; text-style: bold; color: $text-accent; }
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
