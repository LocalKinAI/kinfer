//go:build darwin

package metalengine

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// kinMetal takes all it needs or does not run: with less free than the
// weights and what it holds beside them, llama.cpp reads the model.
func TestRoomIsTheWeightsAndWhatIsHeldBesideThem(t *testing.T) {
	const weights = 21_713_462_848 // ornith-1.5:35b
	if err := fits(weights, weights+Beside); err != nil {
		t.Errorf("just enough free: %v", err)
	}
	if err := fits(weights, weights+Beside-1); err == nil {
		t.Error("a byte short of what it needs, and it was let in")
	}
	// llama.cpp's 24 GB fit where kinMetal's 31 do not
	if err := fits(weights, 26<<30); err == nil {
		t.Error("26 GiB free holds the weights and not what kinMetal keeps beside them")
	}
}

// A model whose kinmetal ended by itself is not given to kinMetal again in
// this process, by any of its names.
func TestAModelWhoseEngineGaveOutIsNotUsable(t *testing.T) {
	dir := t.TempDir()
	prog := filepath.Join(dir, "kinmetal")
	if err := os.WriteFile(prog, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KINFER_METAL", "1")
	t.Setenv("KINFER_METAL_BIN", prog)
	blob := filepath.Join(dir, "sha256-aaeb")
	if err := os.WriteFile(blob, []byte("not a model"), 0o644); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "ornith.gguf")
	if err := os.Symlink(blob, link); err != nil {
		t.Skip("no links here:", err)
	}
	gaveOut.Store(realPath(blob), time.Now())
	defer gaveOut.Delete(realPath(blob))
	if _, out := gaveOut.Load(realPath(link)); !out {
		t.Error("the link to a file that gave out does not name it")
	}
	if Usable(blob) || Usable(link) {
		t.Error("a model whose engine gave out is still given to kinMetal")
	}
}
