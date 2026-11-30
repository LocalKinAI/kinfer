package server

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/LocalKinAI/kinfer/internal/engine"
)

// The speeds of one file are kept apart by engine and placement: what kinMetal
// wrote is not what llama.cpp with experts in host memory wrote.
func TestSpeedBookKeepsEnginesApart(t *testing.T) {
	dir := t.TempDir()
	b := &speedBook{dir: filepath.Join(dir, "speeds")}
	model := filepath.Join(dir, "ornith.gguf")
	os.WriteFile(model, []byte("x"), 0o644)
	metal := engine.Kind{Engine: "kinMetal", Where: "all on the GPU"}
	host := engine.Kind{Engine: "llama.cpp", Where: "experts of 18 of 41 layers in host memory"}

	for _, v := range []float64{150, 165, 160, 900} { // 900: one odd reply, outvoted
		b.note(model, metal, 1, v)
	}
	b.note(model, metal, 4, 70)
	b.note(model, host, 4, 20.04)

	m := b.read(model, metal).medians()
	if m[1] != 165 || m[4] != 70 || len(m) != 2 {
		t.Errorf("kinMetal: got %v, want 1: 165 (the median of four), 4: 70", m)
	}
	h := b.read(model, host).medians()
	if h[4] != 20 || len(h) != 1 {
		t.Errorf("llama.cpp with host experts: got %v, want only 4: 20", h)
	}
	if got := b.read(model, engine.Kind{Engine: "MLX"}).medians(); got != nil {
		t.Errorf("nothing measured: got %v", got)
	}

	for i := 0; i < 2*speedsKept; i++ {
		b.note(model, metal, 2, float64(i))
	}
	if v := b.read(model, metal).Together[2]; len(v) != speedsKept || v[0] != speedsKept {
		t.Errorf("kept %v, want the last %d", v, speedsKept)
	}
}

// fakeKinded is a generator that says what it is.
type fakeKinded struct {
	generator
	busy int
}

func (f fakeKinded) Kind() engine.Kind {
	return engine.Kind{Engine: "kinMetal", Where: "all on the GPU"}
}
func (f fakeKinded) Path() string                     { return "/models/ornith.gguf" }
func (f fakeKinded) Load() (waiting, busy, slots int) { return 0, f.busy, 4 }

// A reply's speed is kept with the number written together, itself counted;
// short replies and replies that paid for a reload are not kept.
func TestNoteSpeed(t *testing.T) {
	s := &Server{speeds: &speedBook{dir: t.TempDir()}}
	k := engine.Kind{Engine: "kinMetal", Where: "all on the GPU"}
	s.noteSpeed(fakeKinded{busy: 0}, 0, engine.Stats{EvalTokens: 300, EvalDuration: 2e9})
	s.noteSpeed(fakeKinded{busy: 3}, 2, engine.Stats{EvalTokens: 300, EvalDuration: 4e9})
	s.noteSpeed(fakeKinded{busy: 9}, 9, engine.Stats{EvalTokens: 300, EvalDuration: 5e9})
	s.noteSpeed(fakeKinded{}, 0, engine.Stats{EvalTokens: 10, EvalDuration: 1e8})
	s.noteSpeed(fakeKinded{}, 0, engine.Stats{EvalTokens: 300, EvalDuration: 1e9, ReloadDuration: 1})
	got := s.speeds.read("/models/ornith.gguf", k).Together
	if len(got[1]) != 1 || got[1][0] != 150 || len(got[4]) != 2 || got[4][0] != 75 || got[4][1] != 60 || len(got) != 2 {
		t.Errorf("got %v, want 1: [150], 4: [75 60]", got)
	}
}
