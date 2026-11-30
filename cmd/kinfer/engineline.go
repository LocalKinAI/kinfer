package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"
)

// loaded is what the daemon answers a load with, beside Ollama's fields: the
// engine that took the model, where its weights are, the written speeds
// measured on this machine with that engine and placement (by how many replies
// were written together), and the replies waiting and being written now.
type loaded struct {
	Engine  string          `json:"engine"`
	Where   string          `json:"engine_where"`
	Speed   map[int]float64 `json:"speed"`
	SpeedAt *time.Time      `json:"speed_at"`
	Waiting int             `json:"waiting"`
	Busy    int             `json:"busy"`
	Slots   int             `json:"slots"`
}

// loadModel asks the daemon to load model, as `ollama run` does before its
// prompt, and returns what it says of the engine. A daemon too old to say
// leaves it empty; a failed load is left for the chat to report, as before.
func loadModel(ctx context.Context, base, model string) (loaded, error) {
	var l loaded
	body, _ := json.Marshal(map[string]any{"model": model})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/api/generate", bytes.NewReader(body))
	if err != nil {
		return l, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := kinferClient(0).Do(req)
	if err != nil {
		return l, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return l, fmt.Errorf("%s", resp.Status)
	}
	return l, json.NewDecoder(resp.Body).Decode(&l)
}

// line is what run prints before the first reply, "" when the daemon did not
// say which engine it used:
//
//	ornith-1.5:35b · kinMetal, all on the GPU · ~160 tok/s (measured here)
//	ornith-1.5:35b · llama.cpp, experts of 18 of 41 layers in host memory · 4 replies being written, 86 waiting · ~20 tok/s with 4 together (measured here)
func (l loaded) line(model string, now time.Time) string {
	if l.Engine == "" {
		return ""
	}
	parts := []string{model, l.Engine}
	if l.Where != "" {
		parts[1] += ", " + l.Where
	}
	// Yours is written beside those being written now, or, with some waiting,
	// in a full set of seats once its turn comes.
	together := l.Busy + 1
	if l.Waiting > 0 && l.Slots > 0 {
		together = l.Slots
	}
	if l.Slots > 0 {
		together = min(together, l.Slots)
	}
	if l.Busy > 0 || l.Waiting > 0 {
		s := "none being written"
		if l.Busy == 1 {
			s = "1 reply being written"
		} else if l.Busy > 1 {
			s = fmt.Sprintf("%d replies being written", l.Busy)
		}
		if l.Waiting > 0 {
			s += fmt.Sprintf(", %d waiting", l.Waiting)
		}
		parts = append(parts, s)
	}
	n, tokS, ok := nearest(l.Speed, together)
	switch {
	case !ok:
		parts = append(parts, "speed not measured here yet")
	default:
		s := fmt.Sprintf("~%.0f tok/s", tokS)
		if n != together || together > 1 {
			if n == 1 {
				s += " alone"
			} else {
				s += fmt.Sprintf(" with %d together", n)
			}
		}
		s += " (measured here"
		if l.SpeedAt != nil {
			if ago := now.Sub(*l.SpeedAt); ago > 24*time.Hour {
				s += fmt.Sprintf(", %d days ago", int(ago.Hours()/24))
			}
		}
		s += ")"
		// Only another number written together has been measured: say which
		// way yours goes from it.
		if n < together {
			s += fmt.Sprintf(", slower with %d together", together)
		} else if n > together {
			s += fmt.Sprintf(", faster with %d", together)
		}
		parts = append(parts, s)
	}
	return strings.Join(parts, " · ")
}

// nearest is the speed measured at the number written together closest to
// want, the larger of two as close (slower, so the estimate does not promise
// too much).
func nearest(speed map[int]float64, want int) (n int, tokS float64, ok bool) {
	keys := make([]int, 0, len(speed))
	for k := range speed {
		keys = append(keys, k)
	}
	sort.Ints(keys)
	best := -1
	for _, k := range keys {
		if best < 0 || abs(k-want) <= abs(best-want) {
			best = k
		}
	}
	if best < 0 {
		return 0, 0, false
	}
	return best, speed[best], true
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
