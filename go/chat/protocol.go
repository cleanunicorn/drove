// drove-chat is the interactive terminal client. The parent owns session and
// tool state and passes a private, full-duplex Unix socket on an inherited descriptor.
package main

import (
	"strings"
	"unicode"

	"github.com/charmbracelet/lipgloss"
)

// Version 2 acknowledges submissions and resolves possible image pastes.
const protocolVersion = 2

type Action struct {
	Kind, Value, ID string
	Values          []string
	// Local only. An action can both use a feature and request data (e.g. files).
	tip string
}

type Entry struct {
	ID, Role, Body, Model, Timestamp, Thinking, State, Title, Tail, SearchText string
	ToolName, ToolHelp, OutputID                                               string // optional details for tool calls
	Group                                                                      string // ID of the batch row this call ran in
	Duration                                                                   string // run time of a finished call in a batch, as it ends the Title
	Millis                                                                     int    // the same time in milliseconds
	Stopped, Continuation, Active, Expanded                                    bool
}

type Command struct {
	Name, Description string
	Aliases           []string
	NeedsArg, Confirm bool
}

type Choice struct {
	ID, Label, Detail, Key, Group, Search string
	Selected, Disabled                    bool
}

// Setting is one /permissions choice. A category's tools name it as their Parent.
// Standard says what happens when neither the setting nor Allow all decides.
type Setting struct {
	ID, Label, Parent, Value, Standard string
	AsksWith                           []string // settings that make this one ask too
	Approved                           bool     // already allowed for as long as it lasts
	NoRules                            bool     // asks even where a rule allows it
	Choices                            []Choice
}

type Dialog struct {
	ID, Kind, Title, Body, Hint, Value string
	Rows                               []Choice
	Settings                           []Setting
	Inline                             bool
	ContextBarRow                      *int
	ContextBarPercent                  bool
	PlanView                           bool
}

type Palette struct {
	Primary, Accent, Muted, Good, Warn, Bad, Text, Surface, Background lipgloss.Color
	Dark                                                               bool
}

// Strip controls before measuring or styling data from tools and models.
// Preserve newlines and tabs for Markdown and code blocks.
func clean(s string) string {
	return strings.Map(func(r rune) rune {
		if r != '\n' && r != '\t' && unicode.IsControl(r) {
			return -1
		}
		return r
	}, s)
}

// A Frame replaces the status, with optional changes to mostly static data.
// A non-nil Entries replaces everything at or after Start (including deletes).
type Frame struct {
	Logo                                            *Logo
	Version                                         int
	Bye                                             bool
	Model, Cwd, Theme, Reasoning                    string
	Status, Activity, Phase, Hint, Thinking         string
	Busy, ShowPane, Follow, Tools, BatchesCollapsed bool
	TrackTips                                       bool
	TipID                                           string
	Elapsed, Quiet, Pulse, Start                    int
	Stream                                          *requestStream
	Pane                                            PaneState
	Sampling                                        map[string]float64
	Palettes                                        map[string]Palette
	Commands                                        []Command
	History                                         []string
	Images                                          []Choice
	Dialog                                          *Dialog
	Entries                                         []Entry
	Events                                          []Action
}
