package chat

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/LocalKinAI/kinfer/internal/tools"
)

// Qwen4 has a prompt format llama.cpp renders as plain ChatML, which is wrong
// in every turn. Its rules come from the model's Python encoder
// (encoding_qwen4.py in Qwen/Qwen4-35B-A3B), which the chat template in its
// GGUFs writes out in Jinja; this follows them and is checked against that
// template (testdata/qwen4).
//
//   - Every prompt opens with a system turn that states the reasoning effort,
//     "Reasoning effort is set to high." by default, and the functions join
//     it. The caller's system prompt is a turn of its own after it.
//   - The reply opens at <think>, with no newline after it; the model writes
//     its reasoning or closes the block at once. With effort off the prompt
//     closes it: <think></think>.
//   - Every earlier assistant turn is <think>reasoning</think>content, its
//     reasoning kept (the encoder's preserve_thinking is true by default)
//     and both trimmed, its calls written straight after.
//   - Tool results have a role of their own: <|im_start|>tool, the result,
//     and a newline before <|im_end|>.

var qwen4 = &Template{
	Name:      "qwen4",
	toolFmt:   tools.FunctionXML,
	renderAll: renderQwen4,
	opens:     func(th Thinking) bool { return qwen4Effort(th) != "off" },
}

// qwen4Sig is the line Qwen4's template opens every prompt with, the effort
// joined to it as a variable. Qwen3.8's templates say "Reasoning effort is set
// to xhigh. …" too, but as whole strings, one for each level.
var qwen4Sig = regexp.MustCompile(`'Reasoning effort is set to '\s*[+~]\s*[a-z_]+`)

// isQwen4 recognises Qwen4's template.
func isQwen4(tmpl string) bool {
	return qwen4Sig.MatchString(tmpl) && strings.Contains(tmpl, "<|im_start|>tool")
}

// renderQwen4 renders a conversation for the model's next reply.
func renderQwen4(msgs []Message, ts []tools.Tool, th Thinking) string {
	effort := qwen4Effort(th)

	var b strings.Builder
	b.WriteString("<|im_start|>system\nReasoning effort is set to " + effort + ".")
	if len(ts) > 0 {
		b.WriteString("\n\n" + tools.Qwen4Declare(ts))
	}
	b.WriteString("<|im_end|>\n")

	for _, m := range msgs {
		switch m.Role {
		case "assistant":
			b.WriteString("<|im_start|>assistant\n<think>")
			b.WriteString(strings.TrimSpace(m.Thinking) + "</think>")
			b.WriteString(strings.TrimSpace(m.Content))
			b.WriteString(tools.Qwen4Calls(m.ToolCalls))
			b.WriteString("<|im_end|>\n")
		case "tool":
			b.WriteString("<|im_start|>tool\n" + m.Content + "\n<|im_end|>\n")
		case "system", "developer":
			b.WriteString("<|im_start|>system\n" + m.Content + "<|im_end|>\n")
		default:
			b.WriteString("<|im_start|>user\n" + m.Content + "<|im_end|>\n")
		}
	}

	b.WriteString("<|im_start|>assistant\n<think>")
	if effort == "off" {
		b.WriteString("</think>")
	}
	return b.String()
}

// qwen4Effort is the level the prompt states. Qwen4 takes xhigh, high, low
// and off, high when nobody says; the other names callers use are read as
// the nearest of these.
func qwen4Effort(th Thinking) string {
	if th.Off {
		return "off"
	}
	switch e := strings.ToLower(strings.TrimSpace(th.Effort)); e {
	case "off", "none":
		return "off"
	case "low", "minimal":
		return "low"
	case "xhigh", "max", "ultra":
		return "xhigh"
	default: // "", "medium", "high"
		if n, err := strconv.Atoi(e); err == nil && n >= 1 && n <= 100 {
			switch {
			case n <= 33:
				return "low"
			case n <= 66:
				return "high"
			default:
				return "xhigh"
			}
		}
		return "high"
	}
}
