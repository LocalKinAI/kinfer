package engine

import (
	"fmt"
	"strings"
)

// Kind is which engine serves a loaded model and where its weights are, as
// `kinfer run` and /api/ps show them. The same model writes at very different
// speeds through kinMetal, through llama.cpp with all of it on the GPU, and
// through llama.cpp with experts left in host memory — ornith on the Mac Studio
// 119-132 tok/s alone the first way and 23-46 the last — and a reply does not
// say which it got.
type Kind struct {
	Engine string // "kinMetal", "llama.cpp", "MLX"
	Where  string // a few words: "all on the GPU", "experts of 18 of 41 layers in host memory"

	// Wants is what the GPU must have free for the model to be loaded as it
	// runs best, where it was loaded with less: kinMetal stood back for want
	// of room, or experts were left in host memory. Zero otherwise.
	Wants uint64
}

// SetWants records what the model wants of the GPU; see Kind.Wants. Call
// before the engine serves.
func (e *Engine) SetWants(n uint64) { e.kind.Wants = n }

// Kind is llama.cpp and where Open placed the model.
func (e *Engine) Kind() Kind { return e.kind }

// whereOf says where llama.cpp has a model's weights: on the GPU or the CPU,
// the experts of how many layers left in host memory (negative: all of them),
// split with how many other machines, and whether it drafts.
func whereOf(onGPU bool, hostExperts, layers, peers, draft int) string {
	var parts []string
	switch {
	case !onGPU:
		parts = append(parts, "on the CPU")
	case hostExperts < 0:
		parts = append(parts, "every layer's experts in host memory")
	case hostExperts > 0:
		parts = append(parts, fmt.Sprintf("experts of %d of %d layers in host memory", hostExperts, layers))
	default:
		parts = append(parts, "all on the GPU")
	}
	if peers == 1 {
		parts = append(parts, "split with 1 other machine")
	} else if peers > 1 {
		parts = append(parts, fmt.Sprintf("split with %d other machines", peers))
	}
	if draft > 0 {
		parts = append(parts, "drafting")
	}
	return strings.Join(parts, ", ")
}
