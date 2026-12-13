//go:build darwin

// Package metalengine serves a model through kinMetal: an engine of our own
// for Apple's GPUs, written for one family of model at a time (today the
// qwen35moe family: ornith), which is why it is faster there than an engine
// for every model can be. It is a program of its own (kinmetal, in Rust on
// Metal); this package starts it for a model, hands it conversations already
// written out as the model reads them, and gives back what it writes, as it
// writes it. Everything a dialect needs — turns, thinking, functions — is the
// server's, as with the other engines; kinMetal only reads and writes tokens.
//
// A picture is read by the model's projector, llama.cpp's as with the other
// engine (libmtmd, in this process), which gives an embedding for each of the
// picture's cells; kinMetal takes those where the picture stands among the
// tokens, each cell at its row and column.
//
// A reply that is held to a format, or drawn with penalties or a top-k of the
// caller's, is chosen here, token by token, by the sampler and the grammar
// the other engine uses: kinMetal says what may follow and is told what does.
//
// It is on wherever the program is there (KINFER_METAL=0 turns it off), and
// the program is looked for where KINFER_METAL_BIN says, beside this binary
// (where the release puts it), and in ~/.kinfer/bin.
package metalengine

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
	"unsafe"

	"github.com/LocalKinAI/kinfer/internal/chat"
	"github.com/LocalKinAI/kinfer/internal/engine"
	"github.com/LocalKinAI/kinfer/internal/llama"
	"github.com/LocalKinAI/kinfer/internal/nativelib"
	"github.com/LocalKinAI/kinfer/internal/sampling"
	"github.com/LocalKinAI/kinfer/internal/store"
	"github.com/LocalKinAI/kinfer/internal/tools"
)

// The families kinMetal is written for: ornith's, and Qwen3.8-Flash-Next's
// (an engine of its own in the same program, its experts read from the SSD).
const (
	famOrnith = "qwen35moe"
	famFlash  = "qwen4exp"
)

// FlashNeed is what kinMetal must have of the GPU to start Flash-Next: its
// dense weights (4.6 GB), a conversation's room (2 GB at 32,768 tokens), the
// buffers a prompt is read in (3.5 GB) and an arena of 8 GB at least for its
// experts. It takes what is free beyond that for the arena, up to half the
// machine's memory: on the 48 GB MacBook Pro 24 GB, where every token then
// reads some ten experts from the SSD; on a machine that holds them all, none.
const FlashNeed = 20 << 30

func archOf(path string) string {
	if sh, err := store.ReadShape(path); err == nil {
		return sh.Arch
	}
	return ""
}

// Need is about what kinMetal needs of the GPU for the model at path.
func Need(path string) uint64 {
	if archOf(path) == famFlash {
		return FlashNeed
	}
	st, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return uint64(st.Size()) + Beside
}

// Beside is about what kinMetal holds beside a model's weights: the keys,
// values and hidden rows of every position of its room (65,536 tokens), its
// tables, and the buffers a question is read in. Measured with ornith, 21.7 GB
// of weights: 31 GB wired in all (llama.cpp: 24 to 30, by the room it is given).
const Beside = 9 << 30

// gaveOut is the models whose kinmetal ended by itself after it had begun to
// serve (a fault of the GPU, memory taken from under it): llama.cpp reads
// them for the rest of this process's life. That is a runner's, which ends
// when its model is unloaded: the next fresh load tries kinMetal again.
var gaveOut sync.Map // the file, its links followed → when

func realPath(path string) string {
	if r, err := filepath.EvalSymlinks(path); err == nil {
		return r
	}
	return path
}

// room is nil when the GPU has free what kinMetal needs for the model at
// path. kinMetal takes all it needs or does not run: it does not size itself
// to what is left, as llama.cpp does, and wiring more than the machine can
// give stalls the whole of it. A count that is short is read again for a
// moment: an engine just closed is still in it.
func room(path string) error {
	st, err := os.Stat(path)
	if err != nil {
		return nil
	}
	var short error
	flash := archOf(path) == famFlash
	for i := 0; i < 20; i++ {
		d, ok := llama.Accelerator()
		if !ok {
			return nil
		}
		if flash {
			short = enough(FlashNeed, d.Free)
		} else {
			short = fits(uint64(st.Size()), d.Free)
		}
		if short == nil {
			return nil
		}
		time.Sleep(100 * time.Millisecond)
	}
	return short
}

func fits(weights, free uint64) error {
	return enough(weights+Beside, free)
}

func enough(need, free uint64) error {
	if free < need {
		return RoomError{Need: need, Free: free}
	}
	return nil
}

func program() string {
	if p := os.Getenv("KINFER_METAL_BIN"); p != "" {
		return p
	}
	var dirs []string
	if exe, err := os.Executable(); err == nil {
		dirs = append(dirs, filepath.Dir(exe))
	}
	if home, err := os.UserHomeDir(); err == nil {
		dirs = append(dirs, filepath.Join(home, ".kinfer", "bin"))
	}
	for _, d := range dirs {
		p := filepath.Join(d, "kinmetal")
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

// asked: kinMetal is used unless KINFER_METAL=0. Until v0.11.0 it had to be
// asked for with KINFER_METAL=1, which still means on.
func asked() bool {
	return os.Getenv("KINFER_METAL") != "0"
}

// Usable reports that the model at path is one kinMetal runs and that it is
// not turned off and is there to run.
func Usable(path string) bool {
	if !asked() || program() == "" {
		return false
	}
	if _, out := gaveOut.Load(realPath(path)); out {
		return false
	}
	switch archOf(path) {
	case famOrnith:
		return true
	case famFlash:
		return flashOurs(path)
	}
	return false
}

// flashOurs: kinMetal takes Flash-Next wherever it runs. Measured for v0.11.0
// with the IQ3_S pack and kinMetal 926a28d, the model loaded: on the 96 GB Mac
// Studio (every expert in its arena) 7,500-token questions read at 758-769
// tok/s against llama.cpp's 743-752, a story 47-52 against 42; on the 48 GB
// MacBook Pro (40 GB of GPU, a 24 GB arena, the rest from the SSD) questions
// 931-942 against 935-989, a story new to it 32 against 34 and again 52
// against 34, the first answer after a start in 12 s against 20.5. The first
// question after a load reads slower while the arena fills. Where it cannot
// start (too little room for its experts) llama.cpp reads the model, as for
// any model kinMetal stands back from. KINFER_METAL_FLASH=0 gives it to
// llama.cpp.
//
// Its engine reads the family's sizes from the file: Flash-Next's (48 layers
// 2,560 wide, 512 experts of 640, ten a token) and Qwen4-35B-A3B's (40 layers
// and its drafting one, 2,048 wide, 256 experts of 512, eight a token).
func flashOurs(path string) bool {
	if os.Getenv("KINFER_METAL_FLASH") == "0" {
		return false
	}
	sh, err := store.ReadShape(path)
	return err == nil && flashShape(sh)
}

// flashShape: the shapes kinMetal's Flash-Next engine has been checked on:
// Flash-Next, and Qwen4-35B-A3B (whose block count has its drafting block).
func flashShape(sh store.Shape) bool {
	return (sh.Layers == 48 && sh.EmbedDim == 2560 && sh.Experts == 512) ||
		(sh.Layers == 41 && sh.EmbedDim == 2048 && sh.Experts == 256)
}

// Engine is a model in a kinmetal process.
type Engine struct {
	path  string
	tpl   *chat.Template
	model llama.Model // its vocabulary only: the template and the counting of tokens
	vocab llama.Vocab
	// a think block's tokens, for a grammar that holds what comes after one;
	// and a tool call's
	thinkOpen, thinkClose llama.Token
	callOpen, callClose   llama.Token

	cmd   *exec.Cmd
	stdin io.WriteCloser // kinmetal ends when this closes: with us, however we end
	base  string
	ctx   int // the tokens of the longest conversation there may be: all of the room
	per   int // and of one when every seat is taken
	slots int
	http  *http.Client
	flash bool // Qwen3.8-Flash-Next: its experts in an arena, read from the SSD as needed

	// The projector a model with pictures reads them through, and the last
	// pictures it read: a conversation shows its pictures again with every
	// turn, and they are not read twice.
	mtmd  llama.Mtmd
	width int
	eye   sync.Mutex
	seen  []*picture

	busy      atomic.Int32
	promptTok atomic.Int64
	evalTok   atomic.Int64
	broken    atomic.Bool
	// ready once kinmetal has answered; closing once we end it ourselves: a
	// kinmetal that ends between the two ended by itself (gaveOut)
	ready   atomic.Bool
	closing atomic.Bool
	once    sync.Once
}

// picture is a picture as the projector read it: its cells' embeddings in a
// file kinmetal reads them from, and how the cells lie.
type picture struct {
	sum    [sha256.Size]byte
	file   string
	across int
	cells  int
	// requests that have named the file to kinmetal and are not over
	users int
}

// picturesKept is how many pictures' embeddings are kept (a few megabytes each).
const picturesKept = 8

// Open starts kinmetal for the model at path and waits until it answers.
func Open(path string, opts engine.Options) (*Engine, error) {
	start := time.Now()
	// llama.cpp's library is bound for the template and the tokenizer: no
	// weights are loaded through it.
	libDir, err := nativelib.Prepare()
	if err != nil {
		return nil, err
	}
	if err := llama.Bind(libDir); err != nil {
		return nil, err
	}
	if err := room(path); err != nil {
		return nil, err
	}
	mp := llama.DefaultModelParams()
	mp.VocabOnly = 1
	model := llama.LoadModel(path, mp)
	if model == 0 {
		return nil, fmt.Errorf("kinMetal: cannot read %s", path)
	}
	e := &Engine{path: path, model: model, vocab: llama.GetVocab(model), tpl: chat.FromModel(model, path),
		ctx: 32768, slots: 4, http: &http.Client{}}
	e.thinkOpen, e.thinkClose = oneToken(e.vocab, "<think>"), oneToken(e.vocab, "</think>")
	e.callOpen, e.callClose = oneToken(e.vocab, "<tool_call>"), oneToken(e.vocab, "</tool_call>")
	if opts.Slots > 0 {
		e.slots = min(opts.Slots, 8)
	}
	// A conversation's room costs memory whether it is used or not (keys and
	// values for every position), so the room is 65,536 tokens in all, as
	// the other engine's: shared out among the conversations at once, and
	// shared out anew, fewer and longer, for one too long for its share
	// (kinmetal's KGPU_FLEX). -ctx is a conversation's share.
	e.per = 65536 / e.slots / 64 * 64
	if opts.ContextSize > 0 {
		e.per = min(max(opts.ContextSize, 2048), 131072/e.slots) / 64 * 64
	}
	e.ctx = e.per * e.slots
	flash := archOf(path) == famFlash
	e.flash = flash
	if flash {
		// one conversation at a time, of 32,768 tokens (-ctx: as many as it says)
		e.slots, e.per = 1, 32768
		if opts.ContextSize > 0 {
			e.per = min(max(opts.ContextSize, 2048), 131072) / 64 * 64
		}
		e.ctx = e.per
	}

	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		llama.FreeModel(model)
		return nil, err
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()
	e.base = "http://127.0.0.1:" + strconv.Itoa(port)

	e.cmd = exec.Command(program(), path, "serve", strconv.Itoa(port))
	e.cmd.Env = append(os.Environ(), "KGPU_CTX="+strconv.Itoa(e.per), "KGPU_SLOTS="+strconv.Itoa(e.slots), "KGPU_FLEX=1", "KINMETAL_STDIN=1")
	if e.stdin, err = e.cmd.StdinPipe(); err != nil {
		llama.FreeModel(model)
		return nil, err
	}
	out, err := e.cmd.StderrPipe()
	if err != nil {
		llama.FreeModel(model)
		return nil, err
	}
	e.cmd.Stdout = io.Discard
	if err := e.cmd.Start(); err != nil {
		llama.FreeModel(model)
		return nil, fmt.Errorf("kinMetal: %w", err)
	}
	go func() {
		sc := bufio.NewScanner(out)
		for sc.Scan() {
			log.Printf("kinmetal: %s", sc.Text())
		}
	}()
	go func() {
		e.cmd.Wait()
		if e.ready.Load() && !e.closing.Load() {
			gaveOut.Store(realPath(path), time.Now())
			log.Printf("kinMetal: the engine ended by itself with %s loaded: llama.cpp reads this model until it is next loaded afresh", filepath.Base(path))
		}
		e.broken.Store(true)
	}()

	// (the projector is loaded while kinmetal gets ready; Qwen4's pictures are
	// read by kinmetal's Flash-Next engine as ornith's are)
	if opts.Projector != "" {
		if !llama.EncodesAlone() {
			log.Printf("kinMetal: pictures: this build's libmtmd cannot read them for it; the model reads text only")
		} else if e.mtmd = llama.LoadProjector(opts.Projector, model, 0); e.mtmd == 0 {
			log.Printf("kinMetal: pictures: %s could not be loaded; the model reads text only", opts.Projector)
		} else if sh, err := store.ReadShape(path); err != nil || sh.EmbedDim <= 0 {
			// (the model is open for its vocabulary only: its width is read from the file)
			log.Printf("kinMetal: pictures: the model's width could not be read; it reads text only")
			llama.FreeProjector(e.mtmd)
			e.mtmd = 0
		} else {
			e.width = sh.EmbedDim
			log.Printf("kinMetal: pictures read through %s", filepath.Base(opts.Projector))
		}
	}
	deadline := time.Now().Add(5 * time.Minute)
	for {
		if e.broken.Load() {
			e.Close()
			return nil, errors.New("kinMetal: the engine stopped while loading (see its lines above)")
		}
		if resp, err := e.http.Get(e.base + "/api/version"); err == nil {
			resp.Body.Close()
			break
		}
		if time.Now().After(deadline) {
			e.Close()
			return nil, errors.New("kinMetal: the engine did not answer within five minutes")
		}
		time.Sleep(50 * time.Millisecond)
	}
	e.ready.Store(true)
	log.Printf("kinMetal: %s ready in %v (%d conversations at once of %d tokens each, or fewer and longer: %d in all; template %s)",
		filepath.Base(path), time.Since(start).Round(time.Millisecond), e.slots, e.per, e.ctx, e.tpl.Name)
	return e, nil
}

func thinking(p engine.GenParams) chat.Thinking {
	return chat.Thinking{Off: p.NoThink, On: p.Think, Effort: p.Effort, KeepAll: p.KeepThinking}
}

// Chat is ChatFull without the statistics.
func (e *Engine) Chat(ctx context.Context, msgs []chat.Message, p engine.GenParams, onToken func(string)) (string, error) {
	s, _, err := e.ChatFull(ctx, msgs, p, onToken)
	return s, err
}

// ChatFull generates a reply to msgs, streaming it to onToken.
func (e *Engine) ChatFull(ctx context.Context, msgs []chat.Message, p engine.GenParams, onToken func(string)) (string, engine.Stats, error) {
	var pictures [][]byte
	for _, m := range msgs {
		pictures = append(pictures, m.Images...)
	}
	if len(pictures) > 0 && e.mtmd == 0 {
		return "", engine.Stats{}, engine.PictureError{Err: engine.ErrNoPictures}
	}
	th := thinking(p)
	prompt := e.tpl.RenderWith(msgs, p.Tools, th)
	var b strings.Builder
	emit := func(s string) {
		b.WriteString(s)
		if onToken != nil {
			onToken(s)
		}
	}
	if p.Resume != "" {
		text := p.Resume
		if e.tpl.OpensThink(th) {
			text = strings.TrimPrefix(text, "<think>")
		}
		prompt += text
		b.WriteString(p.Resume)
	} else if e.tpl.OpensThink(th) {
		// the prompt opened the thinking: what reads the reply is told so
		emit("<think>")
	}

	opt := map[string]any{"temperature": p.Temperature, "top_p": p.TopP}
	if p.MaxTokens > 0 {
		opt["num_predict"] = p.MaxTokens
	}
	if p.Seed != 0 {
		opt["seed"] = p.Seed
	}
	ask := map[string]any{"model": "kinmetal", "prompt": prompt, "raw": true, "stream": true, "options": opt}
	var looked time.Duration
	if len(pictures) > 0 {
		t := time.Now()
		parts, used, err := e.look(prompt, pictures)
		defer e.release(used)
		if err != nil {
			return "", engine.Stats{}, err
		}
		ask["parts"], looked = parts, time.Since(t)
	}
	if smp := e.sampler(p, th); smp != nil {
		defer smp.Close()
		st, err := e.held(ctx, ask, smp, p, emit, looked)
		return b.String(), st, err
	}
	body, _ := json.Marshal(ask)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.base+"/api/generate", bytes.NewReader(body))
	if err != nil {
		return "", engine.Stats{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	e.busy.Add(1)
	defer e.busy.Add(-1)
	resp, err := e.http.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return b.String(), engine.Stats{}, ctx.Err()
		}
		return b.String(), engine.Stats{}, fmt.Errorf("kinMetal: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		var e2 struct{ Error string }
		if json.Unmarshal(msg, &e2) == nil && e2.Error != "" {
			return "", engine.Stats{}, errors.New(e2.Error)
		}
		return "", engine.Stats{}, fmt.Errorf("kinMetal: %s", strings.TrimSpace(string(msg)))
	}

	var st engine.Stats
	rd := bufio.NewReaderSize(resp.Body, 1<<16)
	for {
		line, err := rd.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			var ev struct {
				Response   string `json:"response"`
				Error      string `json:"error"`
				Done       bool   `json:"done"`
				DoneReason string `json:"done_reason"`
				PromptN    int    `json:"prompt_eval_count"`
				Cached     int    `json:"prompt_eval_cached"`
				PromptNs   int64  `json:"prompt_eval_duration"`
				EvalN      int    `json:"eval_count"`
				EvalNs     int64  `json:"eval_duration"`
			}
			if jerr := json.Unmarshal(line, &ev); jerr == nil {
				if ev.Error != "" {
					return b.String(), st, errors.New(ev.Error)
				}
				if ev.Response != "" {
					emit(ev.Response)
				}
				if ev.Done {
					st = engine.Stats{Truncated: ev.DoneReason == "length", PromptTokens: ev.PromptN, CachedTokens: ev.Cached,
						EvalTokens: ev.EvalN, PromptEvalDuration: time.Duration(ev.PromptNs) + looked, EvalDuration: time.Duration(ev.EvalNs)}
					e.promptTok.Add(int64(ev.PromptN))
					e.evalTok.Add(int64(ev.EvalN))
				}
			}
		}
		if err != nil {
			if err == io.EOF {
				break
			}
			if ctx.Err() != nil {
				return b.String(), st, ctx.Err()
			}
			return b.String(), st, fmt.Errorf("kinMetal: %w", err)
		}
	}
	return b.String(), st, nil
}

// marker: one of the tags a reply writes (a think block's, a tool call's).
func (e *Engine) marker(tok llama.Token) bool {
	return tok != sampling.NoToken &&
		(tok == e.thinkOpen || tok == e.thinkClose || tok == e.callOpen || tok == e.callClose)
}

// oneToken is the token text is, when it is exactly one and reads back as
// text, or sampling.NoToken.
func oneToken(v llama.Vocab, text string) llama.Token {
	toks, err := llama.Tokenize(v, text, false, true)
	if err != nil || len(toks) != 1 || llama.TokenToPiece(v, toks[0], true) != text {
		return sampling.NoToken
	}
	return toks[0]
}

// sampler is the sampler a reply is chosen with here, token by token, or nil
// when kinmetal can write it by itself: a reply held to a format (as the
// other engine holds it: not one that declares tools, whose reply may be a
// call, nor a resumed one), or one drawn with penalties or a top-k that are
// not kinmetal's own (none, and 40).
func (e *Engine) sampler(p engine.GenParams, th chat.Thinking) *sampling.Sampler {
	format := len(p.Format) > 0 && len(p.Tools) == 0 && p.Resume == ""
	own := sampling.PenaltiesOn(p.Params) || (p.Temperature > 0 && p.TopK != 40)
	if !format && !own {
		return nil
	}
	smp := sampling.New(p.Params, llama.NVocab(e.vocab))
	if format {
		thinking := e.tpl.OpensThink(th)
		rules, err := tools.JSONGrammar(p.Format)
		switch {
		case err != nil:
			log.Printf("kinMetal: the reply's format goes unchecked: %v", err)
			format = false
		case thinking && e.thinkClose == sampling.NoToken:
			format = false
		default:
			if err := smp.Constrain(sampling.Grammar{Vocab: e.vocab, Rules: rules, Whole: true, Trigger: sampling.NoToken,
				Open: e.thinkOpen, Close: e.thinkClose, Thinking: thinking}); err != nil {
				log.Printf("kinMetal: the reply's format goes unchecked: %v", err)
				format = false
			}
		}
	}
	if !format && !own {
		smp.Close()
		return nil
	}
	return smp
}

// held writes a reply chosen here: kinmetal reads the conversation and says
// what may follow, the sampler draws, kinmetal is told and says what may
// follow that. The text is put together as the other engine puts it.
func (e *Engine) held(ctx context.Context, ask map[string]any, smp *sampling.Sampler, p engine.GenParams, emit func(string), looked time.Duration) (engine.Stats, error) {
	e.busy.Add(1)
	defer e.busy.Add(-1)
	start := time.Now()
	// kinmetal sends the likeliest tokens only where that is all a draw looks
	// at (a megabyte less a token): a greedy draw, or a top-k well inside the
	// list. A grammar that allows none of them asks for the whole row.
	top := 0
	if p.Temperature <= 0 || (p.TopK > 0 && p.TopK <= likeliest/4) {
		top = likeliest
	}
	logits := make([]float32, llama.NVocab(e.vocab))
	ids := make([]llama.Token, likeliest)
	body, _ := json.Marshal(map[string]any{"prompt": ask["prompt"], "parts": ask["parts"], "top": top})
	seat, n, asked, cached, err := e.row(ctx, "/hold/open", body, ids, logits)
	if err != nil {
		return engine.Stats{}, err
	}
	defer e.letGo(seat)
	st := engine.Stats{PromptTokens: asked, CachedTokens: cached, PromptEvalDuration: time.Since(start) + looked}
	began := time.Now()
	done := func() {
		st.EvalDuration = time.Since(began)
		e.promptTok.Add(int64(st.PromptTokens))
		e.evalTok.Add(int64(st.EvalTokens))
	}
	var out strings.Builder
	emitted := 0
	for {
		var tok llama.Token
		if n == 0 {
			tok = smp.Draw(logits)
		} else if tok = smp.DrawFrom(ids[:n], logits[:n]); tok == sampling.NoToken {
			body, _ := json.Marshal(map[string]any{"seat": seat})
			if _, _, _, _, err := e.row(ctx, "/hold/row", body, ids, logits); err != nil {
				done()
				return st, err
			}
			tok = smp.Draw(logits)
		}
		if llama.IsEOG(e.vocab, tok) {
			break
		}
		piece := llama.TokenToPiece(e.vocab, tok, false)
		if piece == "" && e.marker(tok) {
			// (Qwen4's file makes these tags control tokens, which a piece
			// leaves out: the reply's thinking and calls need them written)
			piece = llama.TokenToPiece(e.vocab, tok, true)
		}
		if piece == "" {
			break
		}
		out.WriteString(piece)
		st.EvalTokens++
		// (a stop marker leaked as text ends the reply; only whole characters are sent)
		text, stop := e.tpl.TrimStop(out.String())
		if len(text) > emitted {
			if pending := text[emitted:]; utf8.ValidString(pending) {
				emit(pending)
				emitted = len(text)
			}
		}
		if stop {
			break
		}
		if p.MaxTokens > 0 && st.EvalTokens >= p.MaxTokens {
			st.Truncated = true
			break
		}
		if err := ctx.Err(); err != nil {
			done()
			return st, err
		}
		body, _ := json.Marshal(map[string]any{"seat": seat, "token": tok})
		var err error
		if _, n, _, _, err = e.row(ctx, "/hold/next", body, ids, logits); err != nil {
			if strings.Contains(err.Error(), "this engine keeps") {
				st.Truncated = true // the conversation's room is full
				break
			}
			done()
			return st, err
		}
	}
	done()
	return st, nil
}

// likeliest is how many of the likeliest tokens kinmetal is asked for.
const likeliest = 512

// row asks kinmetal for what may follow and reads it: into logits, one for
// every token of the vocabulary (top 0), or the likeliest top tokens into ids
// and what each may into the start of logits. With the seat the conversation
// is on, and how many tokens it was asked and had in mind already.
func (e *Engine) row(ctx context.Context, path string, body []byte, ids []llama.Token, logits []float32) (seat, top, asked, cached int, err error) {
	fail := func(err error) (int, int, int, int, error) { return 0, 0, 0, 0, err }
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.base+path, bytes.NewReader(body))
	if err != nil {
		return fail(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := e.http.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return fail(ctx.Err())
		}
		return fail(fmt.Errorf("kinMetal: %w", err))
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		var e2 struct{ Error string }
		if json.Unmarshal(msg, &e2) == nil && e2.Error != "" {
			return fail(errors.New(e2.Error))
		}
		return fail(fmt.Errorf("kinMetal: %s", strings.TrimSpace(string(msg))))
	}
	seat, _ = strconv.Atoi(resp.Header.Get("X-Seat"))
	top, _ = strconv.Atoi(resp.Header.Get("X-Top"))
	asked, _ = strconv.Atoi(resp.Header.Get("X-Asked"))
	cached, _ = strconv.Atoi(resp.Header.Get("X-Cached"))
	n := len(logits)
	if top > 0 {
		if top > len(ids) {
			return fail(fmt.Errorf("kinMetal: %d tokens where %d were asked for", top, len(ids)))
		}
		if _, err := io.ReadFull(resp.Body, unsafe.Slice((*byte)(unsafe.Pointer(&ids[0])), top*4)); err != nil {
			return fail(fmt.Errorf("kinMetal: %w", err))
		}
		n = top
	}
	if _, err := io.ReadFull(resp.Body, unsafe.Slice((*byte)(unsafe.Pointer(&logits[0])), n*4)); err != nil {
		return fail(fmt.Errorf("kinMetal: %w", err))
	}
	return seat, top, asked, cached, nil
}

// letGo ends a conversation chosen here: its seat is free for another.
func (e *Engine) letGo(seat int) {
	body, _ := json.Marshal(map[string]any{"seat": seat})
	if resp, err := e.http.Post(e.base+"/hold/close", "application/json", bytes.NewReader(body)); err == nil {
		resp.Body.Close()
	}
}

// look cuts a prompt with pictures into what kinmetal reads: its text as
// tokens and each picture as its cells' embeddings, in order.
// The pictures it names stay where they are until release.
func (e *Engine) look(prompt string, pictures [][]byte) (parts []map[string]any, used []*picture, err error) {
	e.eye.Lock()
	defer e.eye.Unlock()
	mp, err := llama.TokenizeMedia(e.mtmd, prompt, pictures)
	if err != nil {
		return nil, nil, engine.PictureError{Err: err}
	}
	defer mp.Free()
	chunks, err := mp.Parts()
	if err != nil {
		return nil, nil, engine.PictureError{Err: err}
	}
	n := 0
	for _, c := range chunks {
		if c.Picture() {
			n++
		}
	}
	if n != len(pictures) {
		return nil, nil, engine.PictureError{Err: fmt.Errorf("%d pictures were cut into %d parts: not a layout kinMetal reads", len(pictures), n)}
	}
	parts = make([]map[string]any, 0, len(chunks))
	n = 0
	for _, c := range chunks {
		if !c.Picture() {
			parts = append(parts, map[string]any{"ids": c.Tokens})
			continue
		}
		pic, err := e.read(pictures[n], c)
		if err != nil {
			return nil, used, engine.PictureError{Err: err}
		}
		n++
		pic.users++
		used = append(used, pic)
		parts = append(parts, map[string]any{"picture": map[string]any{
			"file": pic.file, "across": pic.across, "key": binary.LittleEndian.Uint32(pic.sum[:4])}})
	}
	return parts, used, nil
}

// release lets go of the pictures a request named.
func (e *Engine) release(used []*picture) {
	e.eye.Lock()
	defer e.eye.Unlock()
	for _, p := range used {
		p.users--
	}
}

// read gives a picture's embeddings: kept from the last time it was shown,
// or read by the projector now and written where kinmetal finds them.
func (e *Engine) read(image []byte, c llama.MediaPart) (*picture, error) {
	sum := sha256.Sum256(image)
	for i, p := range e.seen {
		if p.sum == sum && p.across == c.Across && p.cells == c.Across*c.Down {
			e.seen = append(append(e.seen[:i:i], e.seen[i+1:]...), p)
			return p, nil
		}
	}
	v, err := llama.EncodeMedia(e.mtmd, c, e.width)
	if err != nil {
		return nil, err
	}
	if len(v) == 0 {
		return nil, errors.New("the projector gave nothing for a picture")
	}
	f, err := os.CreateTemp("", "kinmetal-picture-*.f32")
	if err != nil {
		return nil, err
	}
	_, err = f.Write(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(f.Name())
		return nil, err
	}
	p := &picture{sum: sum, file: f.Name(), across: c.Across, cells: c.Across * c.Down}
	e.seen = append(e.seen, p)
	// the oldest go, but for those a request still names
	for i := 0; i < len(e.seen)-1 && len(e.seen) > picturesKept; {
		if e.seen[i].users > 0 {
			i++
			continue
		}
		os.Remove(e.seen[i].file)
		e.seen = append(e.seen[:i:i], e.seen[i+1:]...)
	}
	return p, nil
}

// CountTokens is how many tokens msgs render to.
func (e *Engine) CountTokens(msgs []chat.Message, p engine.GenParams) (int, error) {
	toks, err := llama.Tokenize(e.vocab, e.tpl.RenderWith(msgs, p.Tools, thinking(p)), true, true)
	return len(toks), err
}

func (e *Engine) Broken() bool                       { return e.broken.Load() }
func (e *Engine) ToolFormat() tools.Format           { return e.tpl.ToolFormat() }
func (e *Engine) PromptTokens() int64                { return e.promptTok.Load() }
func (e *Engine) EvalTokens() int64                  { return e.evalTok.Load() }
func (e *Engine) Drafts() (drafted, accepted int64)  { return 0, 0 }
func (e *Engine) Reuse() (tokens int64, entries int) { return 0, 0 }
func (e *Engine) ToolGrammar() (held, redrawn int64) { return 0, 0 }
func (e *Engine) Context() (perSlot, most int)       { return e.per, e.ctx }
func (e *Engine) Path() string                       { return e.path }

// Kind is kinMetal: all of ornith on the GPU (it does not open a model that
// does not fit, llama.cpp does), Flash-Next's experts in an arena there.
func (e *Engine) Kind() engine.Kind {
	if e.flash {
		return engine.Kind{Engine: "kinMetal", Where: "experts in a GPU arena, read from the SSD as needed"}
	}
	return engine.Kind{Engine: "kinMetal", Where: "all on the GPU"}
}

// Load is how many requests wait, how many are being answered, and the seats.
func (e *Engine) Load() (waiting, busy, slots int) {
	n := int(e.busy.Load())
	return max(n-e.slots, 0), min(n, e.slots), e.slots
}

// Close ends the kinmetal process and gives its memory back.
func (e *Engine) Close() {
	e.once.Do(func() {
		e.closing.Store(true)
		if e.stdin != nil {
			e.stdin.Close()
		}
		if e.cmd != nil && e.cmd.Process != nil {
			done := make(chan struct{})
			go func() {
				for !e.broken.Load() {
					time.Sleep(20 * time.Millisecond)
				}
				close(done)
			}()
			select {
			case <-done:
			case <-time.After(3 * time.Second):
				e.cmd.Process.Kill()
			}
		}
		e.eye.Lock()
		for _, p := range e.seen {
			os.Remove(p.file)
		}
		e.seen = nil
		llama.FreeProjector(e.mtmd)
		e.mtmd = 0
		e.eye.Unlock()
		llama.FreeModel(e.model)
	})
}
