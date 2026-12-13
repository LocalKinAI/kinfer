package tools

import (
	"encoding/json"
	"strings"
)

// Qwen4 writes its functions and calls as the FunctionXML family does, in
// words of its own (encoding_qwen4.py in Qwen/Qwen4-35B-A3B, and the chat
// template in its GGUFs): the schemas as Python's json.dumps prints them, one
// to a line, a one-line example in place of the FunctionXML reminder, and a
// call written straight after the text before it, with no newline between.

// Qwen4Declare is the tool section of Qwen4's first system turn.
func Qwen4Declare(ts []Tool) string {
	var b strings.Builder
	b.WriteString("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n")
	b.WriteString("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
	for _, t := range ts {
		// The encoder writes a function given without its type as a function.
		t.Type = "function"
		raw, err := json.Marshal(t)
		if err != nil {
			continue // a tool that will not marshal cannot be offered
		}
		s, err := PythonJSON(raw)
		if err != nil {
			continue
		}
		b.WriteString(s)
		b.WriteString("\n")
	}
	b.WriteString("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
	b.WriteString("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")
	return b.String()
}

// Qwen4Calls is an assistant turn's calls as Qwen4 wrote them: a string
// argument as it is, any other value as json.dumps prints it.
func Qwen4Calls(calls []Call) string {
	var b strings.Builder
	for _, c := range calls {
		b.WriteString("<tool_call>\n<function=" + c.Name + ">\n")
		for _, kv := range objectFields(callArguments(c.Arguments)) {
			b.WriteString("<parameter=" + kv.key + ">\n" + qwen4Value(kv.value) + "\n</parameter>\n")
		}
		b.WriteString("</function>\n</tool_call>")
	}
	return b.String()
}

func qwen4Value(v json.RawMessage) string {
	var s string
	if json.Unmarshal(v, &s) == nil {
		return s
	}
	if p, err := PythonJSON(v); err == nil {
		return p
	}
	return string(v)
}
