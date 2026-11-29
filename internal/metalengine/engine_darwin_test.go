//go:build darwin

package metalengine

import (
	"fmt"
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

// Flash-Next needs its fixed start of the GPU, whatever the size of its file.
func TestFlashNextNeedsItsStartNotItsFile(t *testing.T) {
	if err := enough(FlashNeed, FlashNeed); err != nil {
		t.Errorf("just enough free: %v", err)
	}
	if err := enough(FlashNeed, FlashNeed-1); err == nil {
		t.Error("a byte short, and it was let in")
	}
	if FlashNeed > 24<<30 || FlashNeed < 16<<30 {
		t.Errorf("FlashNeed %d: the 48 GB laptop's 40 GB of GPU must hold it beside a 24 GB arena's other half", FlashNeed)
	}
}

// Flash-Next goes to kinMetal where the GPU cannot hold its file (the laptop),
// and stays with llama.cpp where it can (the Mac Studio).
func TestFlashNextGoesWhereTheGPUCannotHoldIt(t *testing.T) {
	const file = 83_617_662_656 // the IQ3_S pack's two shards
	if !larger(file, 40_200_000_000) {
		t.Error("the 48 GB laptop's 40 GB of GPU holds an 84 GB file?")
	}
	if larger(file, 94_500_000_000) {
		t.Error("the Mac Studio's 94.5 GB of GPU does not hold an 84 GB file?")
	}
	dir := t.TempDir()
	for k, n := range []int{3, 5} {
		p := filepath.Join(dir, fmt.Sprintf("m-%05d-of-00002.gguf", k+1))
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if got := shardBytes(filepath.Join(dir, "m-00001-of-00002.gguf")); got != 8 {
		t.Errorf("two shards of 3 and 5 bytes: %d", got)
	}
}
