//go:build !darwin

// Package metalengine serves a model through kinMetal, an engine of our own
// for Apple's GPUs: there is none off a Mac.
package metalengine

import (
	"context"
	"errors"

	"github.com/LocalKinAI/kinfer/internal/chat"
	"github.com/LocalKinAI/kinfer/internal/engine"
	"github.com/LocalKinAI/kinfer/internal/tools"
)

// Beside is what kinMetal holds beside a model's weights (see the Mac's file).
const Beside = 9 << 30

// Need is what kinMetal needs of the GPU for a model: nothing off a Mac.
func Need(path string) uint64 { return 0 }

// Usable is false off a Mac.
func Usable(path string) bool { return false }

// Engine is never made off a Mac.
type Engine struct{}

// Open fails off a Mac.
func Open(path string, opts engine.Options) (*Engine, error) {
	return nil, errors.New("kinMetal runs on Apple's GPUs only")
}

func (e *Engine) Chat(ctx context.Context, msgs []chat.Message, p engine.GenParams, onToken func(string)) (string, error) {
	return "", errors.New("kinMetal runs on Apple's GPUs only")
}
func (e *Engine) ChatFull(ctx context.Context, msgs []chat.Message, p engine.GenParams, onToken func(string)) (string, engine.Stats, error) {
	return "", engine.Stats{}, errors.New("kinMetal runs on Apple's GPUs only")
}
func (e *Engine) CountTokens(msgs []chat.Message, p engine.GenParams) (int, error) { return 0, nil }
func (e *Engine) Broken() bool                                                     { return true }
func (e *Engine) ToolFormat() tools.Format                                         { return tools.Format(0) }
func (e *Engine) PromptTokens() int64                                              { return 0 }
func (e *Engine) EvalTokens() int64                                                { return 0 }
func (e *Engine) Drafts() (drafted, accepted int64)                                { return 0, 0 }
func (e *Engine) Reuse() (tokens int64, entries int)                               { return 0, 0 }
func (e *Engine) ToolGrammar() (held, redrawn int64)                               { return 0, 0 }
func (e *Engine) Context() (perSlot, most int)                                     { return 0, 0 }
func (e *Engine) Load() (waiting, busy, slots int)                                 { return 0, 0, 0 }
func (e *Engine) Kind() engine.Kind                                                { return engine.Kind{Engine: "kinMetal"} }
func (e *Engine) Close()                                                           {}
