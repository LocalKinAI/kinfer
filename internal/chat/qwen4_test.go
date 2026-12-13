package chat

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/LocalKinAI/kinfer/internal/tools"
)

// TestQwen4MatchesTheModelsOwnTemplate renders each case as kinfer would and
// compares it with what Qwen4's own template rendered (testdata/qwen4).
func TestQwen4MatchesTheModelsOwnTemplate(t *testing.T) {
	dir := filepath.Join("testdata", "qwen4")
	cases, err := filepath.Glob(filepath.Join(dir, "case_*.json"))
	if err != nil || len(cases) == 0 {
		t.Fatalf("no cases in %s: %v", dir, err)
	}
	for _, p := range cases {
		t.Run(filepath.Base(p), func(t *testing.T) {
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			want, err := os.ReadFile(strings.TrimSuffix(p, ".json") + ".txt")
			if err != nil {
				t.Fatal(err)
			}
			var c struct {
				EnableThinking  *bool        `json:"enable_thinking"`
				ReasoningEffort string       `json:"reasoning_effort"`
				Tools           []tools.Tool `json:"tools"`
				Messages        []struct {
					Role             string `json:"role"`
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					ToolCalls        []struct {
						Function struct {
							Name      string          `json:"name"`
							Arguments json.RawMessage `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"messages"`
			}
			if err := json.Unmarshal(raw, &c); err != nil {
				t.Fatal(err)
			}
			var th Thinking
			if c.EnableThinking != nil {
				th.Off, th.On = !*c.EnableThinking, *c.EnableThinking
			}
			th.Effort = c.ReasoningEffort
			var msgs []Message
			for _, m := range c.Messages {
				msg := Message{Role: m.Role, Content: m.Content, Thinking: m.ReasoningContent}
				for _, tc := range m.ToolCalls {
					msg.ToolCalls = append(msg.ToolCalls, tools.Call{Name: tc.Function.Name, Arguments: tc.Function.Arguments})
				}
				msgs = append(msgs, msg)
			}

			got := qwen4.RenderWith(msgs, c.Tools, th)
			if got != string(want) {
				t.Errorf("prompt differs from the template's\n--- got\n%s\n--- want\n%s", got, want)
			}
			if opens := qwen4.OpensThink(th); opens != !strings.HasSuffix(got, "</think>") {
				t.Errorf("OpensThink = %v for a prompt ending %q", opens, got[len(got)-20:])
			}
		})
	}
}

// TestQwen4IsKnownByItsTemplate: Qwen4's template gets its own renderer, and
// the Qwen3.8 templates that speak of a reasoning effort too do not.
func TestQwen4IsKnownByItsTemplate(t *testing.T) {
	read := func(p string) string {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	if got := FromTemplate(read(filepath.Join("testdata", "qwen4", "template.jinja")), "x.gguf"); got != qwen4 {
		t.Errorf("Qwen4's template gave %q", got.Name)
	}
	for _, name := range []string{"ornith-1.5-35b.jinja", "qwen3.8-27b.jinja", "qwen3.8-flash-next.jinja"} {
		if isQwen4(read(filepath.Join("testdata", "reasoning", name))) {
			t.Errorf("%s taken for Qwen4's", name)
		}
	}
}

// TestQwen4Effort: the names callers give an effort, as the level Qwen4 takes.
func TestQwen4Effort(t *testing.T) {
	for _, c := range []struct {
		th   Thinking
		want string
	}{
		{Thinking{}, "high"},
		{Thinking{On: true}, "high"},
		{Thinking{Off: true, Effort: "xhigh"}, "off"},
		{Thinking{Effort: "off"}, "off"},
		{Thinking{Effort: "none"}, "off"},
		{Thinking{Effort: "minimal"}, "low"},
		{Thinking{Effort: "low"}, "low"},
		{Thinking{Effort: "medium"}, "high"},
		{Thinking{Effort: "high"}, "high"},
		{Thinking{Effort: "max"}, "xhigh"},
		{Thinking{Effort: "XHigh"}, "xhigh"},
		{Thinking{Effort: "20"}, "low"},
		{Thinking{Effort: "50"}, "high"},
		{Thinking{Effort: "90"}, "xhigh"},
		{Thinking{Effort: "bogus"}, "high"},
	} {
		if got := qwen4Effort(c.th); got != c.want {
			t.Errorf("qwen4Effort(%+v) = %q, want %q", c.th, got, c.want)
		}
		if opens := qwen4.OpensThink(c.th); opens != (c.want != "off") {
			t.Errorf("OpensThink(%+v) = %v", c.th, opens)
		}
	}
}
