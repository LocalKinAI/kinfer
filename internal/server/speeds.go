package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"sync"
	"time"

	"github.com/LocalKinAI/kinfer/internal/engine"
)

// speeds.go: how fast each model has written its replies on this machine, kept
// by the engine and placement it had and by how many replies were written
// together, so that `kinfer run` and /api/ps can say what to expect before the
// first word — and say it from this machine's own replies, not from a formula.
// A model kinMetal serves and the same file llama.cpp serves with experts in
// host memory are different entries: on the Mac Studio one wrote ornith at
// 119-132 tok/s alone, the other at 23-46.

// kinded is an engine that says which it is and where its model is.
type kinded interface {
	Kind() engine.Kind
	Path() string
}

// minSpeedTokens is the shortest reply whose speed is kept: a few tokens are
// timed mostly by the first step's set-up.
const minSpeedTokens = 32

// speedsKept is how many of the last replies' speeds are kept at each number
// written together; the figure shown is their median.
const speedsKept = 9

// speedBook keeps the speeds in a directory, a file for each model, engine and
// placement, written whole and renamed into place: the runners of several
// models write beside one another.
type speedBook struct {
	dir string
	mu  sync.Mutex
}

// speedFile is one model's speeds with one engine and placement.
type speedFile struct {
	Model  string `json:"model"`
	Engine string `json:"engine"`
	Where  string `json:"where"`
	// written tok/s of the last replies, newest last, by how many replies were
	// being written together while it was
	Together map[int][]float64 `json:"together"`
	At       time.Time         `json:"at"`
}

func (b *speedBook) name(path string, k engine.Kind) string {
	h := sha256.Sum256([]byte(realPath(path) + "\x00" + k.Engine + "\x00" + k.Where))
	return filepath.Join(b.dir, hex.EncodeToString(h[:8])+".json")
}

// read is what has been measured for path with k; empty when nothing has.
func (b *speedBook) read(path string, k engine.Kind) speedFile {
	var f speedFile
	data, err := os.ReadFile(b.name(path, k))
	if err != nil || json.Unmarshal(data, &f) != nil || f.Engine != k.Engine || f.Where != k.Where {
		return speedFile{}
	}
	return f
}

// note keeps a reply's speed. A file that cannot be written loses the
// measurement and nothing else: the reply has been answered.
func (b *speedBook) note(path string, k engine.Kind, together int, tokS float64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	f := b.read(path, k)
	f.Model, f.Engine, f.Where = realPath(path), k.Engine, k.Where
	if f.Together == nil {
		f.Together = map[int][]float64{}
	}
	v := append(f.Together[together], float64(int(tokS*10+0.5))/10)
	if len(v) > speedsKept {
		v = v[len(v)-speedsKept:]
	}
	f.Together[together], f.At = v, time.Now()
	data, err := json.MarshalIndent(f, "", " ")
	if err != nil || os.MkdirAll(b.dir, 0o755) != nil {
		return
	}
	name := b.name(path, k)
	tmp := name + ".tmp" + strconv.Itoa(os.Getpid())
	if os.WriteFile(tmp, data, 0o644) != nil || os.Rename(tmp, name) != nil {
		os.Remove(tmp)
	}
}

// medians are the figures shown: at each number written together, the median
// of the replies kept.
func (f speedFile) medians() map[int]float64 {
	if len(f.Together) == 0 {
		return nil
	}
	out := map[int]float64{}
	for n, v := range f.Together {
		if len(v) == 0 {
			continue
		}
		s := append([]float64(nil), v...)
		sort.Float64s(s)
		out[n] = s[len(s)/2]
	}
	return out
}

// noteSpeed keeps a finished reply's written speed: a reply long enough to
// time, that did not pay for a reload of its model on the way. How many were
// written together is the most seen at its start and its end, itself counted.
func (s *Server) noteSpeed(eng generator, before int, st engine.Stats) {
	k, ok := eng.(kinded)
	if !ok || s.speeds == nil || st.EvalTokens < minSpeedTokens || st.EvalDuration <= 0 || st.ReloadDuration > 0 {
		return
	}
	_, after, slots := eng.Load()
	together := max(before, after) + 1
	if slots > 0 {
		together = min(together, slots)
	}
	s.speeds.note(k.Path(), k.Kind(), together, float64(st.EvalTokens)/st.EvalDuration.Seconds())
}

// engineView is what /api/ps and the answer to a load say of a loaded model's
// engine, beside Ollama's fields.
type engineView struct {
	Engine string `json:"engine,omitempty"`
	Where  string `json:"engine_where,omitempty"`
	// what the GPU must have free for the model to be loaded as it runs best,
	// where it was loaded with less (engine.Kind)
	Wants uint64 `json:"wants,omitempty"`
	// written tok/s measured on this machine with this engine and placement,
	// by how many replies were written together (the median of the last few),
	// and when the last was
	Speed   map[int]float64 `json:"speed,omitempty"`
	SpeedAt *time.Time      `json:"speed_at,omitempty"`
	// replies waiting for a seat, being written, and the seats there are
	Waiting int `json:"waiting"`
	Busy    int `json:"busy"`
	Slots   int `json:"slots,omitempty"`
}

// viewOf is eng's engineView; nil for an engine that does not say what it is.
func (s *Server) viewOf(eng generator) *engineView {
	k, ok := eng.(kinded)
	if !ok {
		return nil
	}
	kind := k.Kind()
	v := &engineView{Engine: kind.Engine, Where: kind.Where, Wants: kind.Wants}
	v.Waiting, v.Busy, v.Slots = eng.Load()
	if s.speeds != nil {
		f := s.speeds.read(k.Path(), kind)
		v.Speed = f.medians()
		if !f.At.IsZero() {
			v.SpeedAt = &f.At
		}
	}
	return v
}

// viewFor is the engineView of the chat model loaded as name, if it is.
func (s *Server) viewFor(name string) *engineView {
	path, err := s.store.Resolve(name)
	if err != nil {
		return nil
	}
	s.mu.Lock()
	var eng generator
	if s.curIsLocked(path) {
		eng = s.cur.eng
	}
	s.mu.Unlock()
	if eng == nil {
		return nil
	}
	return s.viewOf(eng)
}
