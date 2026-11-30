package engine

import "testing"

func TestWhereOf(t *testing.T) {
	cases := []struct {
		onGPU                      bool
		host, layers, peers, draft int
		want                       string
	}{
		{true, 0, 41, 0, 1, "all on the GPU, drafting"},
		{true, 18, 41, 0, 0, "experts of 18 of 41 layers in host memory"},
		{true, -1, 41, 0, 0, "every layer's experts in host memory"},
		{true, 0, 61, 1, 0, "all on the GPU, split with 1 other machine"},
		{false, 0, 24, 0, 0, "on the CPU"},
	}
	for _, c := range cases {
		if got := whereOf(c.onGPU, c.host, c.layers, c.peers, c.draft); got != c.want {
			t.Errorf("whereOf(%v, %d, %d, %d, %d) = %q, want %q", c.onGPU, c.host, c.layers, c.peers, c.draft, got, c.want)
		}
	}
}
