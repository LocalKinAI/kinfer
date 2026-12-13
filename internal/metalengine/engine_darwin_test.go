//go:build darwin

package metalengine

import (
	"bytes"
	"encoding/binary"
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

// Flash-Next and Qwen4-35B-A3B are kinMetal's unless KINFER_METAL_FLASH=0;
// the family at a shape its engine has not been checked on is llama.cpp's.
func TestFlashNextIsKinMetalsUnlessSaidOtherwise(t *testing.T) {
	dir := t.TempDir()
	flash := filepath.Join(dir, "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
	qwen4 := filepath.Join(dir, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
	other := filepath.Join(dir, "Qwen4-Other.gguf")
	for path, sh := range map[string][3]uint32{flash: {48, 2560, 512}, qwen4: {41, 2048, 256}, other: {40, 2048, 256}} {
		if err := os.WriteFile(path, header("qwen4exp", sh), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("KINFER_METAL_FLASH", "")
	if !flashOurs(flash) {
		t.Error("Flash-Next not kinMetal's by default")
	}
	if !flashOurs(qwen4) {
		t.Error("Qwen4-35B-A3B not kinMetal's by default")
	}
	if flashOurs(other) {
		t.Error("a shape kinMetal's engine has not been checked on given to it")
	}
	if flashOurs(filepath.Join(dir, "missing.gguf")) {
		t.Error("a file whose shape cannot be read given to kinMetal")
	}
	t.Setenv("KINFER_METAL_FLASH", "0")
	if flashOurs(flash) {
		t.Error("KINFER_METAL_FLASH=0 did not give it to llama.cpp")
	}
}

// header is a GGUF file with only the keys that tell a qwen4exp model's shape:
// its layers, its width and its experts.
func header(arch string, sh [3]uint32) []byte {
	var b bytes.Buffer
	w := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { w(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	w(uint32(3))
	w(uint64(0)) // tensors
	w(uint64(4)) // keys
	str("general.architecture")
	w(uint32(8))
	str(arch)
	for i, k := range []string{"block_count", "embedding_length", "expert_count"} {
		str(arch + "." + k)
		w(uint32(4))
		w(sh[i])
	}
	return b.Bytes()
}

// kinMetal is on unless KINFER_METAL=0; KINFER_METAL=1, which turned it on
// before v0.11.0, still does.
func TestKinMetalIsOnUnlessTurnedOff(t *testing.T) {
	for _, c := range []struct {
		v    string
		want bool
	}{{"", true}, {"1", true}, {"0", false}} {
		t.Setenv("KINFER_METAL", c.v)
		if got := asked(); got != c.want {
			t.Errorf("KINFER_METAL=%q: on %v, want %v", c.v, got, c.want)
		}
	}
	dir := t.TempDir()
	t.Setenv("KINFER_METAL", "")
	t.Setenv("KINFER_METAL_BIN", filepath.Join(dir, "kinmetal"))
	if p := program(); p != filepath.Join(dir, "kinmetal") {
		t.Errorf("KINFER_METAL_BIN not taken: %q", p)
	}
}
