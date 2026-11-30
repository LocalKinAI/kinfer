// Package mlxengine serves a model from a directory of safetensors on MLX —
// the same requests, replies and statistics as internal/engine gives a GGUF
// on llama.cpp, so the server need not know which one it holds.
//
// One goroutine owns MLX. Requests reach it over a channel; each reads its
// prompt alone, then joins the batch that decodes one token for every reply
// per step, and leaves it when its reply ends.
package mlxengine

import (
	"context"
	"errors"
	"fmt"
	"log"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/LocalKinAI/kinfer/internal/chat"
	"github.com/LocalKinAI/kinfer/internal/engine"
	"github.com/LocalKinAI/kinfer/internal/llama"
	"github.com/LocalKinAI/kinfer/internal/mlx"
	"github.com/LocalKinAI/kinfer/internal/mlxmodel"
	"github.com/LocalKinAI/kinfer/internal/nativelib"
	"github.com/LocalKinAI/kinfer/internal/sampling"
	"github.com/LocalKinAI/kinfer/internal/tokenizer"
	"github.com/LocalKinAI/kinfer/internal/tools"
)

// Defaults when Options leave them to the engine.
const (
	defaultSlots = 8
	defaultCtx   = 32768
	prefillChunk = 2048
	cacheLimit   = 4 << 30
	// stepRows is the widest batch whose step is evaluated with a step's
	// command buffers (mlx.AsyncEvalStep). On an M3 Ultra they took a step
	// of Qwen3.8-27B from 33 to 26 ms with one row and 43 to 38 with four,
	// and changed nothing with sixteen.
	stepRows = 8
)

// IsModelDir reports whether path is a directory MLX can serve: a
// config.json, a tokenizer.json and safetensors.
func IsModelDir(path string) bool {
	st, err := os.Stat(path)
	if err != nil || !st.IsDir() {
		return false
	}
	for _, f := range []string{"config.json", "tokenizer.json"} {
		if _, err := os.Stat(filepath.Join(path, f)); err != nil {
			return false
		}
	}
	m, _ := filepath.Glob(filepath.Join(path, "*.safetensors"))
	return len(m) > 0
}

// Engine is one loaded MLX model.
type Engine struct {
	path  string
	model *mlxmodel.Qwen35
	tok   *tokenizer.Tokenizer
	tpl   *chat.Template
	eos   map[int32]bool
	slots int
	ctx   int
	opts  engine.Options

	jobs chan *job
	quit chan struct{}
	done chan struct{}
	once sync.Once

	// prof, when KINFER_MLX_PROFILE is set, adds up where the run loop's
	// time goes and logs it every ten seconds.
	prof *profile

	// pool keeps recently read prompts' caches; nil when -prefix is off.
	pool *prefixPool

	waiting, busy      atomic.Int32
	promptTok, evalTok atomic.Int64
	// reusedTok is the prompt tokens of promptTok a pooled prompt gave.
	reusedTok atomic.Int64
	broken    atomic.Bool

	// drafts is the most tokens a reply writing alone drafts a pass with
	// the model's MTP head (solo); 0 when it has none or -draft is off.
	// depth chooses how many of them each pass drafts.
	drafts            int
	depth             *depths
	drafted, accepted atomic.Int64
	// ahead and behind count the passes that were recorded before the one
	// before them was read, and the ones that had to be recorded after.
	ahead, behind atomic.Int64
	// together is whether replies writing at once draft too (passDepth).
	together bool
}

type job struct {
	ctx    context.Context
	prompt []int32
	params engine.GenParams
	frags  chan string
	done   chan struct{}
	stats  engine.Stats
	err    error

	out      []byte // the reply so far, as bytes
	emitted  int    // how much of out has been sent
	gen      []int32
	maxGen   int
	admitted time.Time
	firstTok time.Time
	deadline time.Time
	rng      *rand.Rand
	last     int32

	// checkpoints are where the prompt is pooled as it is read.
	checkpoints []checkpoint

	// distinct is every token the reply has used, each once, for penalties
	// over the whole reply: they ask only whether a token was seen, and the
	// whole reply runs to tens of thousands of tokens a step.
	distinct []int32
	seen     map[int32]bool
}

// history is what the penalties read: the reply so far, or for a window of
// the whole reply its distinct tokens.
func (j *job) history() []int32 {
	if j.params.RepeatLastN < 0 {
		return j.distinct
	}
	return j.gen
}

// Open loads the model in dir.
func Open(dir string, opts engine.Options) (*Engine, error) {
	// The chat template renders through llama.cpp's template engine, so its
	// library is bound even though no GGUF is loaded.
	libDir, err := nativelib.Prepare()
	if err != nil {
		return nil, err
	}
	if err := llama.Bind(libDir); err != nil {
		return nil, err
	}
	libs, err := ensureLibs()
	if err != nil {
		return nil, err
	}
	if err := mlx.Open(libs); err != nil {
		return nil, fmt.Errorf("MLX libraries (%s): %w", libs, err)
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	start := time.Now()
	model, err := mlxmodel.LoadQwen35(dir)
	if err != nil {
		return nil, err
	}

	// MLX keeps freed buffers for reuse up to its whole memory limit. A
	// server's batch and context sizes keep changing, so most of those
	// buffers are of shapes it will not meet again: unchecked they grew past
	// 75 GB beside a 1.7 GB model. A few gigabytes cover the reuse that
	// matters, a decode step's intermediates.
	mlx.SetCacheLimit(cacheLimit)

	tmpl, _ := os.ReadFile(filepath.Join(dir, "chat_template.jinja"))
	e := &Engine{
		path: dir, model: model, tok: tok, opts: opts,
		tpl:   chat.FromTemplate(string(tmpl), dir),
		eos:   map[int32]bool{},
		slots: opts.Slots, ctx: opts.ContextSize,
		jobs: make(chan *job, 1024), quit: make(chan struct{}), done: make(chan struct{}),
	}
	for _, id := range model.Config.EOS() {
		e.eos[id] = true
	}
	for _, s := range []string{"<|im_end|>", "<|endoftext|>"} {
		if id, ok := tok.ID(s); ok {
			e.eos[id] = true
		}
	}
	if e.slots <= 0 {
		e.slots = defaultSlots
	}
	if e.ctx <= 0 {
		e.ctx = defaultCtx
	}
	prefix := opts.PrefixSlots
	if prefix == 0 {
		prefix = engine.DefaultPrefixSlots
	}
	e.pool = newPrefixPool(prefix)
	e.prof = &profile{on: os.Getenv("KINFER_MLX_PROFILE") != "", since: time.Now()}
	if model.CanDraft() && opts.Draft >= 0 {
		switch size := model.Bytes(); {
		case opts.Draft > 0:
			e.drafts = opts.Draft
			e.depth = newDepths(e.drafts)
			e.depth.fixed = e.drafts
			log.Printf("draft: a reply writing alone drafts %d tokens a step with the model's MTP head — -draft -1 turns it off", e.drafts)
		case size < draftsFrom:
			log.Printf("draft: off for a model of %.1f GB, whose steps are too quick for its MTP head's drafts to pay — -draft N drafts N tokens a step",
				float64(size)/1e9)
		case os.Getenv("KINFER_MLX_DRAFT") == "auto":
			// Not the default yet: a reply drafted to another depth can
			// differ from the same reply drafted to five where two tokens
			// were all but equally likely.
			e.drafts = maxDrafts
			e.depth = newDepths(e.drafts)
			log.Printf("draft: a reply writing alone drafts up to %d tokens a step with the model's MTP head, as many as the text it is writing pays for (KINFER_MLX_DRAFT=auto) — -draft N always drafts N, -draft -1 none", e.drafts)
		default:
			e.drafts = maxDrafts
			e.depth = newDepths(e.drafts)
			e.depth.fixed = e.drafts
			log.Printf("draft: a reply writing alone drafts up to %d tokens a step with the model's MTP head — -draft -1 turns it off", e.drafts)
		}
	}
	e.together = e.drafts > 0 && os.Getenv("KINFER_MLX_DRAFT_TOGETHER") != "off"
	if e.together {
		log.Printf("draft: replies writing together draft too, as many tokens each as keep a pass within %d rows (KINFER_MLX_DRAFT_TOGETHER=off: only a reply alone drafts)", passRows)
	}
	log.Printf("mlx: %s loaded in %v — %d layers, %d slots × %d tokens, %d prefix entries, template %s",
		filepath.Base(dir), time.Since(start).Round(time.Millisecond), model.Config.NumHiddenLayers,
		e.slots, e.ctx, max(prefix, 0), e.tpl.Name)
	go e.run()
	return e, nil
}

// Chat is ChatFull without the statistics.
func (e *Engine) Chat(ctx context.Context, msgs []chat.Message, p engine.GenParams, onToken func(string)) (string, error) {
	s, _, err := e.ChatFull(ctx, msgs, p, onToken)
	return s, err
}

// ChatFull generates a reply to msgs, streaming it to onToken.
func (e *Engine) ChatFull(ctx context.Context, msgs []chat.Message, p engine.GenParams, onToken func(string)) (string, engine.Stats, error) {
	for _, m := range msgs {
		if len(m.Images) > 0 {
			return "", engine.Stats{}, errors.New("pictures are not supported by the MLX backend yet")
		}
	}
	th := chat.Thinking{Off: p.NoThink, On: p.Think, Effort: p.Effort, KeepAll: p.KeepThinking}
	prompt := e.tok.Encode(e.tpl.RenderWith(msgs, p.Tools, th), true)
	j := &job{ctx: ctx, prompt: prompt, params: p, frags: make(chan string, 1<<16), done: make(chan struct{})}
	if e.pool != nil {
		j.checkpoints = e.checkpoints(msgs, p, th, prompt)
	}
	if p.Resume != "" {
		text := p.Resume
		if e.tpl.OpensThink(th) {
			text = strings.TrimPrefix(text, "<think>")
		}
		j.prompt = append(j.prompt, e.tok.Encode(text, false)...)
		j.out, j.emitted = []byte(p.Resume), len(p.Resume)
	} else if e.tpl.OpensThink(th) {
		j.out = []byte("<think>")
	}

	e.waiting.Add(1)
	select {
	case e.jobs <- j:
	case <-e.quit:
		e.waiting.Add(-1)
		return "", engine.Stats{}, fmt.Errorf("engine for %s is closed", e.path)
	}

	var b strings.Builder
	for f := range j.frags {
		b.WriteString(f)
		if onToken != nil {
			onToken(f)
		}
	}
	<-j.done
	return b.String(), j.stats, j.err
}

// checkpoints are where prompt is pooled as it is read, as the GGUF engine
// pools a model with recurrent state: at the end of the system prompt, which
// another conversation of the same agent opens with, and at the end of the
// conversation so far as its next turn renders it. The prompt itself ends in
// the opening of a reply, which the next turn renders with what was said, so
// the conversation is rendered again with an assistant turn appended, and the
// two agree exactly as far as the next turn will. Each place is taken back to
// just after a control token: an ordinary token at the edge is tokenized with
// whatever follows it, and a later prompt has something else there.
func (e *Engine) checkpoints(msgs []chat.Message, p engine.GenParams, th chat.Thinking, prompt []int32) []checkpoint {
	agree := func(ms []chat.Message) int {
		ext := e.tok.Encode(e.tpl.RenderWith(ms, p.Tools, th), true)
		n := commonPrefix(prompt, ext)
		for n > 0 && !e.tok.IsSpecial(prompt[n-1]) {
			n--
		}
		if n < minPrefixMatch {
			return 0
		}
		return n
	}
	var cps []checkpoint
	if len(msgs) > 1 && msgs[0].Role == "system" {
		// Rendered with a different first message, the system prompt is where
		// the two part.
		if pos := agree([]chat.Message{msgs[0], {Role: "user", Content: "x"}}); pos > 0 {
			cps = append(cps, checkpoint{pos: pos, shared: true})
		}
	}
	next := append(append([]chat.Message(nil), msgs...), chat.Message{Role: "assistant", Content: "x"})
	if pos := agree(next); pos > 0 && (len(cps) == 0 || pos > cps[0].pos) {
		cps = append(cps, checkpoint{pos: pos})
	}
	return cps
}

// CountTokens is how many tokens msgs render to.
func (e *Engine) CountTokens(msgs []chat.Message, p engine.GenParams) (int, error) {
	th := chat.Thinking{Off: p.NoThink, On: p.Think, Effort: p.Effort, KeepAll: p.KeepThinking}
	return len(e.tok.Encode(e.tpl.RenderWith(msgs, p.Tools, th), true)), nil
}

func (e *Engine) Broken() bool                      { return e.broken.Load() }
func (e *Engine) ToolFormat() tools.Format          { return e.tpl.ToolFormat() }
func (e *Engine) PromptTokens() int64               { return e.promptTok.Load() }
func (e *Engine) EvalTokens() int64                 { return e.evalTok.Load() }
func (e *Engine) Drafts() (drafted, accepted int64) { return e.drafted.Load(), e.accepted.Load() }

// ToolGrammar is always zero: MLX replies are not held to a grammar.
func (e *Engine) ToolGrammar() (held, redrawn int64) { return 0, 0 }

// Reuse is the prompt tokens a pooled prompt gave since the model loaded, and
// how many entries the pool has; it is made once, at load.
func (e *Engine) Reuse() (tokens int64, entries int) {
	if e.pool == nil {
		return e.reusedTok.Load(), 0
	}
	return e.reusedTok.Load(), len(e.pool.entries)
}
func (e *Engine) Context() (perSlot, most int) { return e.ctx, e.ctx }
func (e *Engine) Path() string                 { return e.path }

// Kind is MLX, the model's weights in unified memory for the GPU.
func (e *Engine) Kind() engine.Kind { return engine.Kind{Engine: "MLX", Where: "all on the GPU"} }

// Load is the queue, the replies in progress, and the most there can be.
func (e *Engine) Load() (waiting, busy, slots int) {
	return int(e.waiting.Load()), int(e.busy.Load()), e.slots
}

// Close stops the engine, failing what is queued or running, and frees the
// model.
func (e *Engine) Close() {
	e.once.Do(func() { close(e.quit) })
	<-e.done
}

// run is the one goroutine that uses MLX.
func (e *Engine) run() {
	defer close(e.done)
	batch := e.model.NewBatch()
	// rows[r] is the reply in batch row r, nil for a free row.
	var rows []*job
	defer func() {
		for _, j := range rows {
			if j != nil {
				e.finish(j, fmt.Errorf("engine for %s closed", e.path))
			}
		}
		batch.Free()
		e.pool.free()
		e.model.Free()
	}()

	// pending is the step in flight: its tokens, still on the GPU. While it
	// is pending the next step can already be recorded with those tokens as
	// its input, so the GPU never waits for the host.
	var pending *flight
	defer func() { pending.free() }()
	fail := func(err error) {
		for _, j := range rows {
			if j != nil {
				e.finish(j, err)
			}
		}
		rows = nil
		pending.free()
		pending = nil
		batch.Free()
	}
	// settle reads the pending step's tokens and hands each row its own.
	settle := func() {
		if pending == nil {
			return
		}
		t := time.Now()
		err := e.land(batch, rows, pending)
		pending = nil
		e.prof.add(&e.prof.step, t)
		if err != nil {
			fail(err)
		}
	}
	active := func() int {
		n := 0
		for _, j := range rows {
			if j != nil {
				n++
			}
		}
		return n
	}

	for {
		// Admit: block for work when idle, otherwise take what has arrived.
		for active() < e.slots {
			var j *job
			if active() == 0 {
				select {
				case j = <-e.jobs:
				case <-e.quit:
					e.drain()
					return
				}
			} else {
				select {
				case j = <-e.jobs:
				case <-e.quit:
					e.drain()
					return
				default:
				}
			}
			if j == nil {
				break
			}
			e.waiting.Add(-1)
			// The newcomer's first token is on the host, so the step in
			// flight is finished first and the next one starts from the host.
			settle()
			t := time.Now()
			// A reply that may draft, alone or with the others, has the head
			// read its prompt too.
			alone := e.drafts > 0 && active() == 0 && len(e.jobs) == 0
			c := e.prefill(j, alone || e.together)
			e.prof.add(&e.prof.prefill, t)
			if c == nil {
				continue
			}
			// A reply with the model to itself drafts; it joins the batch, and
			// stops drafting, when another arrives.
			if alone && c.HeadReady() {
				if c = e.solo(j, c); c == nil {
					continue
				}
			}
			t = time.Now()
			// Room for this burst: the rows in use, this one, and the
			// replies queued behind it.
			if batch.Len() == 0 {
				batch.Drafting = e.together
			}
			r, err := batch.Add(c, min(e.slots, active()+1+len(e.jobs)))
			e.prof.add(&e.prof.join, t)
			if err != nil {
				e.finish(j, err)
				continue
			}
			// A batch that grew may have added free rows past r as well.
			for len(rows) < batch.Len() {
				rows = append(rows, nil)
			}
			rows[r] = j
		}
		if active() == 0 {
			settle()
			if active() == 0 && batch.Len() > 0 {
				batch.Free()
				rows = nil
			}
			continue
		}

		// Free rows still cost a step's work each; drop them once they are
		// half the batch and nobody is waiting to take one.
		if free := batch.FreeRows(); free > 0 && free*2 >= batch.Len() && len(e.jobs) == 0 {
			settle()
			t := time.Now()
			moved, err := batch.Compact()
			e.prof.add(&e.prof.leave, t)
			if err != nil {
				fail(err)
				continue
			}
			kept := make([]*job, len(moved))
			for old, nu := range moved {
				kept[nu] = rows[old]
			}
			rows = kept
			if active() == 0 {
				continue
			}
		}

		// Record the next step and start it, then deal with the one before
		// while the GPU runs.
		t := time.Now()
		next, err := e.step(batch, rows, pending)
		e.prof.add(&e.prof.step, t)
		e.prof.tick(active())
		if err != nil {
			fail(err)
			continue
		}
		if pending == nil {
			pending = next
			continue
		}
		err = e.land(batch, rows, pending)
		pending = next
		if err != nil {
			fail(err)
		}
	}
}

// passRows is the most rows — replies times the tokens each reads — a pass of
// replies drafting together has. On the M3 Ultra, with Qwen3.8-27B, eight
// rows through the weights cost little more than four and twelve nearly twice
// as much: MLX multiplies up to eight rows by quantized weights with one
// kernel and more with another.
const passRows = 8

// passDepth is how many tokens each row of b drafts in its next pass: as many
// as keep the pass within passRows, so three for two replies, one for three or
// four, none for more. None either while a reply has penalties on: they read
// the tokens before each one, which a pass recorded ahead does not have.
func (e *Engine) passDepth(b *mlxmodel.Qwen35Batch, rows []*job) int {
	if !b.Drafting || b.Len() == 0 {
		return 0
	}
	d := min(e.drafts, passRows/b.Len()-1)
	if d <= 0 {
		return 0
	}
	for _, j := range rows {
		if j != nil && sampling.PenaltiesOn(j.params.Params) {
			return 0
		}
	}
	return d
}

// A flight is a step of the batch recorded and started, not yet read: toks
// are the tokens it writes, one a row for a plain step; for a pass that
// checks drafts, each row's at each of the L positions it read, with how
// many of its drafts each row kept and the token each reads next.
type flight struct {
	toks, kept, next mlx.Array
	L                int
}

func (f *flight) free() {
	if f == nil {
		return
	}
	for _, a := range []mlx.Array{f.toks, f.kept, f.next} {
		if a != 0 {
			a.Free()
		}
	}
	*f = flight{}
}

// land reads f and gives each row what it wrote, releasing the rows whose
// reply ended.
func (e *Engine) land(batch *mlxmodel.Qwen35Batch, rows []*job, f *flight) (err error) {
	defer f.free()
	defer mlx.Recover(&err)
	toks := f.toks.Int32s()
	if f.kept == 0 {
		e.leave(batch, rows, toks)
		return nil
	}
	kept := f.kept.Int32s()
	for r, j := range rows {
		if j == nil {
			continue
		}
		n := int(kept[r])
		e.drafted.Add(int64(f.L - 1))
		for i := 0; i <= n; i++ {
			if !e.accept(j, toks[r*f.L+i]) {
				batch.Release(r)
				rows[r] = nil
				n = i
				break
			}
		}
		e.accepted.Add(int64(n))
	}
	return nil
}

// maxDrafts is the most tokens a step drafts when -draft does not say; how
// many each pass drafts is chosen as the reply goes (depths). On Ollama's
// qwen3.8:27b-mlx on an M5 Max, six replies averaged 72.5 tok/s with five
// drafts every pass against 67.4 with three and 30 with none: MLX's kernels
// for passes of six to sixteen rows (after 0.32.4) make checking five drafts
// cost little more than checking three. On the M3 Ultra a pass of six drafts
// costs a fifth more than one of five, which no rate of agreement pays for;
// prose pays for two.
const maxDrafts = 5

// aheadDepth is the most drafts a pass has for the passes after it to be
// recorded ahead (solo). On the M3 Ultra, with Qwen3.8-27B, that took a pass
// of one draft from 40 to 36 ms and one of two from 44 to 40; a pass of five
// is 52 ms either way — the GPU's own work, the head's five steps among it,
// covers the recording — and recording four passes for each one run is a
// whole core's work.
const aheadDepth = 3

// draftsFrom is the size of weights below which a model does not draft unless
// -draft says so. A small model's step is quick beside its head's, which also
// runs the output layer over the whole vocabulary for every draft: on the M3
// Ultra, Qwen3.5-0.8B in bf16 (1.6 GB) wrote 221 tok/s alone without drafts
// and 141 with three; qwen3.8:27b-mlx (18 GB) went from 30 to 38-75. Where
// between the two drafting starts to pay is not measured; this is a guess.
const draftsFrom = 4e9

// A pass is one pass that checks drafts, recorded and not yet read: the token
// it starts from in a slot, written when the pass is evaluated; the drafts
// the head makes after that token; and the model's reading of all of them on
// c, which the pass has moved on past them.
type pass struct {
	c      *mlxmodel.Qwen35Cache
	mark   mlxmodel.Mark
	slot   *mlx.Slot
	drafts mlx.Array // [1, n]; 0 when the head has none
	logits mlx.Array
	hidden mlx.Array
	best   mlx.Array // each row's likeliest token, for a reply that takes it; else 0
	n      int       // drafts
}

// free releases the pass's arrays and, with cache, the cache it is on.
func (p *pass) free(cache bool) {
	for _, a := range []mlx.Array{p.drafts, p.logits, p.hidden, p.best} {
		if a != 0 {
			a.Free()
		}
	}
	if p.slot != nil {
		p.slot.Free()
	}
	if cache && p.c != nil {
		p.c.Free()
	}
	*p = pass{}
}

// record records, on c, the pass that drafts n tokens after a token and
// checks them. With the token not yet known (tok nil) nothing of it is
// worked out until submit names it; with it known the head starts on the
// drafts at once, while the pass that checks them is still being recorded.
func (e *Engine) record(c *mlxmodel.Qwen35Cache, n int, greedy bool, tok *int32) (p *pass, err error) {
	p = &pass{c: c, slot: mlx.NewSlot(1, 1)}
	defer func() {
		if err != nil {
			p.free(false)
			p = nil
		}
	}()
	defer mlx.Recover(&err)
	if tok != nil {
		p.slot.Set(*tok)
	}
	if p.drafts, err = e.model.DraftFrom(c, p.slot.Array, n); err != nil {
		return p, err
	}
	if p.drafts != 0 {
		p.n = n
		if tok != nil {
			mlx.AsyncEvalStep(p.drafts)
		}
	}
	p.mark = c.Mark()
	if p.logits, p.hidden, err = e.model.VerifyFrom(p.slot.Array, p.drafts, c); err != nil {
		return p, err
	}
	if greedy {
		s := mlx.NewScope()
		p.best = mlx.Astype(mlx.Argmax(p.logits, -1, false), mlx.Int32)
		s.Escape(p.best)
		s.Close()
	}
	return p, nil
}

// submit names the token p starts from and has the GPU begin on it.
func (e *Engine) submit(p *pass, tok int32) (err error) {
	defer mlx.Recover(&err)
	p.slot.Set(tok)
	out := append([]mlx.Array{p.hidden}, p.c.Arrays()...)
	if p.drafts != 0 {
		out = append(out, p.drafts)
	}
	if p.best != 0 {
		out = append(out, p.best)
	} else {
		out = append(out, p.logits)
	}
	mlx.AsyncEvalStep(out...)
	return nil
}

// read waits for p and returns the drafts it checked and the reply's tokens
// at their positions: each as the reply takes it, up to and including the
// first that differs from its draft, or one past the last draft when all
// hold.
func (e *Engine) read(p *pass, j *job) (ds, toks []int32, wait time.Duration, err error) {
	defer mlx.Recover(&err)
	// wait is how long the GPU was still at it: the logits are the last of
	// the pass. What follows is the host's work.
	t := time.Now()
	if p.best != 0 {
		p.best.Eval()
	} else {
		p.logits.Eval()
	}
	wait = time.Since(t)
	if p.drafts != 0 {
		ds = p.drafts.Int32s()
	}
	if p.best == 0 {
		toks, err = e.checkDrafts(p.logits, ds, j)
		return ds, toks, wait, err
	}
	for i, t := range p.best.Int32s() {
		toks = append(toks, t)
		if i < len(ds) && t != ds[i] {
			break
		}
	}
	return ds, toks, wait, nil
}

// solo writes j's reply while it has the model to itself, drafting with the
// MTP head: each pass reads the token the reply is sure of with the drafts
// after it, and the reply keeps as many drafts as the model agrees with,
// then its own token where it stops agreeing. What the pass read past the
// last token kept is taken back from the states it left (Keep). It returns
// when the reply ends (nil) or another request arrives, with j's cache read
// up to j.last, as a batch row's is.
//
// How many drafts a pass has is depths' choice. And a pass cannot be started
// before the one before it is read — where it starts depends on how many
// drafts that one kept — but it can be recorded: while the GPU works on a
// pass, the passes that would follow it keeping none, one or all of its
// drafts are recorded on branches of its cache, the likeliest first, and the
// one that turns out right is started the moment the pass is read. Recording
// a pass is some 9 ms of the host's time for a model of 64 layers, which the
// GPU would otherwise sit out between every two passes.
func (e *Engine) solo(j *job, c *mlxmodel.Qwen35Cache) *mlxmodel.Qwen35Cache {
	greedy := j.params.Temperature <= 0 && !sampling.PenaltiesOn(j.params.Params)
	// room is how many drafts a pass may have once the reply has written
	// taken tokens more: no more than it may still write after the one the
	// pass is sure of.
	room := func(n, taken int) int { return max(0, min(n, j.maxGen-len(j.gen)-taken-1)) }
	cur, err := e.record(c, room(e.depth.next(), 0), greedy, &j.last)
	if err == nil {
		err = e.submit(cur, j.last)
	}
	if err != nil {
		if cur != nil {
			cur.free(false)
		}
		c.Free()
		e.finish(j, err)
		return nil
	}
	var readAt time.Time
	passes, ahead := 0, e.ahead.Load()
	if e.prof.on {
		start, wrote := time.Now(), len(j.gen)
		defer func() {
			log.Printf("mlx profile: a reply alone wrote %d tokens in %d passes, %.1f ms a pass, %d of them recorded ahead; depth now %d, costs %.0f ms, kept %.2f, %d outcomes recorded ahead",
				len(j.gen)-wrote, passes, float64(time.Since(start).Milliseconds())/float64(max(1, passes)), e.ahead.Load()-ahead,
				e.depth.cur, e.depth.cost[1:], e.depth.rate[1:], e.depth.vars)
		}()
	}
	for {
		// While the GPU works on cur: the passes that may come after it.
		n := e.depth.next()
		after := map[int]*pass{}
		var each time.Duration
		if cur.n <= aheadDepth && len(e.jobs) == 0 && !e.closing() {
			t := time.Now()
			for _, kept := range e.depth.likely(cur.n) {
				if len(after) >= e.depth.vars {
					break
				}
				if j.maxGen-len(j.gen)-kept-1 <= 0 {
					continue // the reply ends with this pass
				}
				b, err := cur.c.Branch(cur.mark, kept, cur.hidden)
				if err != nil {
					break
				}
				p, err := e.record(b, room(n, kept+1), greedy, nil)
				if err != nil {
					b.Free()
					break
				}
				after[kept] = p
			}
			if len(after) > 0 {
				each = time.Since(t) / time.Duration(len(after))
			}
		}
		drop := func(but *pass) {
			for _, p := range after {
				if p != but {
					p.free(true)
				}
			}
		}

		ds, toks, wait, err := e.read(cur, j)
		now := time.Now()
		if err != nil {
			drop(nil)
			cur.free(true)
			e.finish(j, err)
			return nil
		}
		e.drafted.Add(int64(len(ds)))
		kept, ended := 0, false
		for i, tok := range toks {
			if !e.accept(j, tok) {
				ended = true
				break
			}
			if i < len(ds) && tok == ds[i] {
				kept++
			}
		}
		e.accepted.Add(int64(kept))
		var ms float64
		if !readAt.IsZero() {
			ms = float64(now.Sub(readAt).Microseconds()) / 1000
		}
		e.depth.observe(cur.n, len(ds), kept, ms)
		readAt = now
		passes++
		// One more outcome is recorded ahead while there is time for it —
		// the GPU still busy when the last was done — and one fewer when
		// recording them held up the reading.
		if len(after) > 0 {
			switch {
			case wait < 500*time.Microsecond && e.depth.vars > 1:
				e.depth.vars--
			case wait > each*3/2 && e.depth.vars <= e.drafts:
				e.depth.vars++
			}
		}
		if ended {
			drop(nil)
			cur.free(true)
			return nil
		}
		if len(e.jobs) > 0 || e.closing() {
			drop(nil)
			c := cur.c
			err := c.Keep(cur.mark, kept, cur.hidden)
			cur.free(false)
			if err != nil {
				c.Free()
				e.finish(j, err)
				return nil
			}
			return c
		}
		// The others go, and cur's cache with them, before the pass is
		// started: a buffer they still held would be copied, not written.
		next := after[kept]
		if next != nil {
			drop(next)
			cur.free(true)
			e.ahead.Add(1)
		} else {
			drop(nil)
			c := cur.c
			err := c.Keep(cur.mark, kept, cur.hidden)
			cur.free(false)
			if err == nil {
				next, err = e.record(c, room(n, 0), greedy, &j.last)
			}
			if err != nil {
				c.Free()
				e.finish(j, err)
				return nil
			}
			e.behind.Add(1)
		}
		if err := e.submit(next, j.last); err != nil {
			next.free(true)
			e.finish(j, err)
			return nil
		}
		cur = next
	}
}

// checkDrafts samples, from evaluated logits [len(drafts)+1, vocab], the
// reply's tokens at the drafts' positions, each with the history before it,
// up to and including the first that differs from its draft, or one past the
// last draft when all hold.
func (e *Engine) checkDrafts(logits mlx.Array, drafts []int32, j *job) (toks []int32, err error) {
	defer mlx.Recover(&err)
	V := logits.Shape()[1]
	n := len(drafts) + 1
	// The tokens taken here are the reply's history for the rows after them,
	// as they will be once the reply takes them, and only until then.
	gen, distinct := len(j.gen), len(j.distinct)
	defer func() {
		for _, t := range j.distinct[distinct:] {
			delete(j.seen, t)
		}
		j.gen, j.distinct = j.gen[:gen], j.distinct[:distinct]
	}()
	for i := 0; i < n; i++ {
		row := mlx.Slice(logits, []int{i, 0}, []int{i + 1, V})
		t, err := e.sample(row, []*job{j})
		row.Free()
		if err != nil {
			return nil, err
		}
		toks = append(toks, t[0])
		if i >= len(drafts) || t[0] != drafts[i] {
			break
		}
		j.gen = append(j.gen, t[0])
		if j.params.RepeatLastN < 0 && !j.seen[t[0]] {
			if j.seen == nil {
				j.seen = map[int32]bool{}
			}
			j.seen[t[0]] = true
			j.distinct = append(j.distinct, t[0])
		}
	}
	return toks, nil
}

// closing reports whether the engine is being closed.
func (e *Engine) closing() bool {
	select {
	case <-e.quit:
		return true
	default:
		return false
	}
}

// leave gives each row its token and releases the rows whose reply ended.
func (e *Engine) leave(batch *mlxmodel.Qwen35Batch, rows []*job, toks []int32) {
	for r, j := range rows {
		if j != nil && !e.accept(j, toks[r]) {
			batch.Release(r)
			rows[r] = nil
		}
	}
}

func (e *Engine) drain() {
	for {
		select {
		case j := <-e.jobs:
			e.waiting.Add(-1)
			e.finish(j, fmt.Errorf("engine for %s closed", e.path))
		default:
			return
		}
	}
}

// prefill reads j's prompt into a fresh cache and takes its first token. It
// returns the cache for the batch, or nil when the reply already ended.
func (e *Engine) prefill(j *job, drafting bool) *mlxmodel.Qwen35Cache {
	if err := j.ctx.Err(); err != nil {
		e.finish(j, err)
		return nil
	}
	e.busy.Add(1)
	j.admitted = time.Now()
	if e.opts.MaxGenerate > 0 {
		j.deadline = j.admitted.Add(e.opts.MaxGenerate)
	}
	seed := j.params.Seed
	if seed == 0 {
		seed = time.Now().UnixNano()
	}
	j.rng = rand.New(rand.NewSource(seed))
	j.maxGen = e.ctx - len(j.prompt)
	if j.params.MaxTokens > 0 {
		j.maxGen = min(j.maxGen, j.params.MaxTokens)
	}
	j.stats.PromptTokens = len(j.prompt)
	if j.maxGen <= 0 {
		j.stats.Truncated = true
		e.finish(j, nil)
		return nil
	}

	// Begin where a pooled prompt this one goes on from ends, and pool this
	// one at its checkpoints, each read up to exactly that point.
	c, read := e.model.NewCache(), 0
	if p := e.pool.match(j.prompt); p != nil {
		c.Free()
		c, read = p.cache.(*mlxmodel.Qwen35Cache).Clone(), len(p.tokens)
		e.reusedTok.Add(int64(read))
		j.stats.CachedTokens = read
	}
	// A reply that will draft has the head read its prompt too; one pooled
	// without it does not draft (HeadReady), since the head would draft
	// without the conversation's start.
	c.Drafting = drafting
	e.prof.prompt(read, len(j.prompt))
	marks := j.checkpoints
	for len(marks) > 0 && marks[0].pos <= read {
		marks = marks[1:]
	}
	var logits mlx.Array
	for read < len(j.prompt) {
		end := min(read+prefillChunk, len(j.prompt))
		if len(marks) > 0 && marks[0].pos < end {
			end = marks[0].pos
		}
		if logits != 0 {
			logits.Free()
		}
		var err error
		logits, err = e.model.Forward([][]int32{j.prompt[read:end]}, c, nil)
		if err != nil {
			c.Free()
			e.finish(j, err)
			return nil
		}
		read = end
		if len(marks) > 0 && read == marks[0].pos {
			e.pool.put(j.prompt[:read], marks[0].shared, func() held { return c.Clone() })
			marks = marks[1:]
		}
	}
	e.promptTok.Add(int64(len(j.prompt)))
	tok, err := e.sample(logits, []*job{j})
	logits.Free()
	if err != nil {
		c.Free()
		e.finish(j, err)
		return nil
	}
	j.stats.PromptEvalDuration = time.Since(j.admitted)
	j.firstTok = time.Now()
	if !e.accept(j, tok[0]) {
		c.Free()
		return nil
	}
	return c
}

// step records one decode step for rows and starts it, returning it in
// flight. in is the step before it when that is still on the GPU — its
// tokens are then this one's input without the host having seen them — or
// nil to take each row's last token from the host.
func (e *Engine) step(b *mlxmodel.Qwen35Batch, rows []*job, in *flight) (f *flight, err error) {
	defer mlx.Recover(&err)
	s := mlx.NewScope()
	defer s.Close()
	// A free row is computed along with the rest and its token ignored; it
	// borrows a live row's sampling so the batch samples as one group.
	var model *job
	for _, j := range rows {
		if j != nil {
			model = j
			break
		}
	}
	var y mlx.Array
	switch {
	case in != nil && in.next != 0:
		y = in.next
	case in != nil:
		y = mlx.Reshape(in.toks, len(rows), 1)
	default:
		last := make([]int32, len(rows))
		for r, j := range rows {
			if j != nil {
				last[r] = j.last
			}
		}
		y = mlx.FromInt32(last, len(rows), 1)
	}
	d := e.passDepth(b, rows)
	L := d + 1
	var logits mlx.Array
	if b.Plain() {
		logits = b.Step(y)
	} else {
		logits = b.Pass(y, d)
	}
	// Each row samples at every position it read, as it would there.
	params := make([]sampling.Params, len(rows)*L)
	hist := make([][]int32, len(rows)*L)
	rngs := make([]*rand.Rand, len(rows)*L)
	for r, j := range rows {
		if j == nil {
			j = model
		}
		for i := 0; i < L; i++ {
			params[r*L+i], hist[r*L+i], rngs[r*L+i] = j.params.Params, j.history(), j.rng
		}
	}
	f = &flight{toks: sampleGraph(logits, params, hist, rngs)}
	out := []mlx.Array{f.toks}
	if !b.Plain() {
		f.next, f.kept = b.Settle(f.toks)
		f.L = L
		out = append(out, f.next, f.kept)
	}
	s.Keep(out...)
	// A few rows' step fits in a few command buffers, so the one after it can
	// be queued while it runs; a wide batch keeps the GPU busy as it is, and
	// what its buffers would hold meanwhile is no longer small.
	if out = append(out, b.Arrays()...); len(rows)*L <= stepRows {
		mlx.AsyncEvalStep(out...)
	} else {
		mlx.AsyncEval(out...)
	}
	return f, nil
}

func (e *Engine) sample(logits mlx.Array, rows []*job) (toks []int32, err error) {
	defer mlx.Recover(&err)
	s := mlx.NewScope()
	defer s.Close()
	params := make([]sampling.Params, len(rows))
	hist := make([][]int32, len(rows))
	rngs := make([]*rand.Rand, len(rows))
	for r, j := range rows {
		params[r], hist[r], rngs[r] = j.params.Params, j.history(), j.rng
	}
	return sampleRows(logits, params, hist, rngs), nil
}

// accept takes j's next token, sends whatever text it completes, and reports
// whether the reply goes on.
func (e *Engine) accept(j *job, tok int32) bool {
	if err := j.ctx.Err(); err != nil {
		e.finish(j, err)
		return false
	}
	if e.eos[tok] {
		e.finish(j, nil)
		return false
	}
	j.gen = append(j.gen, tok)
	j.last = tok
	if j.params.RepeatLastN < 0 && !j.seen[tok] {
		if j.seen == nil {
			j.seen = map[int32]bool{}
		}
		j.seen[tok] = true
		j.distinct = append(j.distinct, tok)
	}
	e.evalTok.Add(1)
	j.out = append(j.out, e.tok.Bytes([]int32{tok})...)

	text, hitStop := e.tpl.TrimStop(string(j.out))
	if len(text) > j.emitted {
		pending := text[j.emitted:]
		// Hold back a character still arriving: a CJK character spans
		// several tokens, and half of one is not printable.
		if n := validPrefix(pending); n > 0 {
			select {
			case j.frags <- pending[:n]:
				j.emitted += n
			default:
			}
		}
	}
	switch {
	case hitStop:
		e.finish(j, nil)
		return false
	case len(j.gen) >= j.maxGen:
		j.stats.Truncated = true
		e.finish(j, nil)
		return false
	case !j.deadline.IsZero() && time.Now().After(j.deadline):
		j.stats.Timeout = true
		e.finish(j, nil)
		return false
	}
	return true
}

func validPrefix(s string) int {
	n := len(s)
	for n > 0 && !utf8.ValidString(s[:n]) {
		n--
	}
	return n
}

// finish ends j: the rest of its text, its statistics, its error.
func (e *Engine) finish(j *job, err error) {
	if !j.admitted.IsZero() {
		e.busy.Add(-1)
	}
	text, _ := e.tpl.TrimStop(strings.ToValidUTF8(string(j.out), "�"))
	if len(text) > j.emitted {
		select {
		case j.frags <- text[j.emitted:]:
		default:
		}
	}
	j.stats.EvalTokens = len(j.gen)
	if !j.firstTok.IsZero() {
		j.stats.EvalDuration = time.Since(j.firstTok)
	}
	j.err = err
	close(j.frags)
	close(j.done)
}

type profile struct {
	on                         bool
	since                      time.Time
	prefill, join, step, leave time.Duration
	steps, rowSteps            int
	pooled, prompts            int // prompt tokens the pool supplied, of all
}

func (p *profile) prompt(pooled, all int) {
	if p.on {
		p.pooled += pooled
		p.prompts += all
	}
}

func (p *profile) add(d *time.Duration, t time.Time) {
	if p.on {
		*d += time.Since(t)
	}
}

func (p *profile) tick(rows int) {
	if !p.on {
		return
	}
	p.steps++
	p.rowSteps += rows
	if el := time.Since(p.since); el > 10*time.Second {
		mem := mlx.MemoryUse()
		log.Printf("mlx profile %v: prefill %v (%d of %d prompt tokens from the pool), join %v, decode %v (%d steps, %.1f rows each, %.1f ms a step), leave %v; memory active %.1f GB, cache %.1f GB, peak %.1f GB",
			el.Round(time.Second), p.prefill.Round(time.Millisecond), p.pooled, p.prompts, p.join.Round(time.Millisecond),
			p.step.Round(time.Millisecond), p.steps, float64(p.rowSteps)/float64(max(1, p.steps)),
			float64(p.step.Microseconds())/1000/float64(max(1, p.steps)), p.leave.Round(time.Millisecond),
			float64(mem.Active)/1e9, float64(mem.Cache)/1e9, float64(mem.Peak)/1e9)
		*p = profile{on: true, since: time.Now()}
	}
}

// Reader renders and tokenizes conversations as an Engine for the model in a
// directory does, without loading its weights: for reading text with the
// model directly, as kinlab eval does to see how readily a model ends a reply
// another wrote.
type Reader struct {
	Tok *tokenizer.Tokenizer
	tpl *chat.Template
}

// NewReader reads the tokenizer and chat template of the model in dir.
func NewReader(dir string) (*Reader, error) {
	libDir, err := nativelib.Prepare()
	if err != nil {
		return nil, err
	}
	if err := llama.Bind(libDir); err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	tmpl, _ := os.ReadFile(filepath.Join(dir, "chat_template.jinja"))
	return &Reader{Tok: tok, tpl: chat.FromTemplate(string(tmpl), dir)}, nil
}

// Reply is msgs as the prompt the model reads and reply as the tokens it
// wrote after it. A reply that opens with the <think> the prompt already
// ends in, as an Engine's do, is read without it.
func (r *Reader) Reply(msgs []chat.Message, think bool, reply string) (prompt, written []int32) {
	th := chat.Thinking{Off: !think, On: think}
	if r.tpl.OpensThink(th) {
		reply = strings.TrimPrefix(reply, "<think>")
	}
	return r.Tok.Encode(r.tpl.RenderWith(msgs, nil, th), true), r.Tok.Encode(reply, true)
}
