package main

import (
	"testing"
	"time"
)

func TestLoadedLine(t *testing.T) {
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	hour := now.Add(-time.Hour)
	old := now.Add(-72 * time.Hour)
	cases := []struct {
		name string
		l    loaded
		want string
	}{
		{"an old daemon says nothing", loaded{}, ""},
		{"never measured", loaded{Engine: "kinMetal", Where: "all on the GPU", Slots: 4},
			"ornith · kinMetal, all on the GPU · speed not measured here yet"},
		{"alone", loaded{Engine: "kinMetal", Where: "all on the GPU", Slots: 4,
			Speed: map[int]float64{1: 160.4, 4: 70}, SpeedAt: &hour},
			"ornith · kinMetal, all on the GPU · ~160 tok/s (measured here)"},
		{"a full house waits and is written four together", loaded{Engine: "llama.cpp", Where: "experts of 18 of 41 layers in host memory",
			Busy: 4, Waiting: 86, Slots: 4, Speed: map[int]float64{1: 46, 3: 25, 4: 20}, SpeedAt: &old},
			"ornith · llama.cpp, experts of 18 of 41 layers in host memory · 4 replies being written, 86 waiting · ~20 tok/s with 4 together (measured here, 3 days ago)"},
		{"two written: the nearest measured, the slower of two as near", loaded{Engine: "MLX", Where: "all on the GPU",
			Busy: 2, Slots: 4, Speed: map[int]float64{2: 90, 4: 60}, SpeedAt: &hour},
			"ornith · MLX, all on the GPU · 2 replies being written · ~60 tok/s with 4 together (measured here), faster with 3"},
		{"busy, only alone measured", loaded{Engine: "kinMetal", Where: "all on the GPU",
			Busy: 4, Waiting: 2, Slots: 4, Speed: map[int]float64{1: 165}, SpeedAt: &hour},
			"ornith · kinMetal, all on the GPU · 4 replies being written, 2 waiting · ~165 tok/s alone (measured here), slower with 4 together"},
		{"busy, its number measured", loaded{Engine: "kinMetal", Where: "all on the GPU",
			Busy: 1, Slots: 4, Speed: map[int]float64{1: 165, 2: 110}, SpeedAt: &hour},
			"ornith · kinMetal, all on the GPU · 1 reply being written · ~110 tok/s with 2 together (measured here)"},
	}
	for _, c := range cases {
		if got := c.l.line("ornith", now); got != c.want {
			t.Errorf("%s:\n got %q\nwant %q", c.name, got, c.want)
		}
	}
}
