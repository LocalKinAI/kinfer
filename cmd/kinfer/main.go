// Command kinfer runs local models: pull them, list them, remove them, and
// serve them over HTTP to whatever wants to talk to a model.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/LocalKinAI/kinfer/internal/chat"
	"github.com/LocalKinAI/kinfer/internal/engine"
	"github.com/LocalKinAI/kinfer/internal/hardware"
	"github.com/LocalKinAI/kinfer/internal/llama"
	"github.com/LocalKinAI/kinfer/internal/nativelib"
	"github.com/LocalKinAI/kinfer/internal/server"
	"github.com/LocalKinAI/kinfer/internal/services"
	"github.com/LocalKinAI/kinfer/internal/store"
)

const usage = `kinfer — a single-file local inference runtime

  kinfer pull <repo>[:quant]   download a model from Hugging Face: a GGUF, or an MLX repo of safetensors
  kinfer pull speech           download this machine's default speech models (Qwen3-ASR; Qwen3-TTS on a Mac)
  kinfer list                  show models kinfer can load, including Ollama's
  kinfer rm <model>            delete a model
  kinfer run <model> [prompt]  chat with a model (no prompt = interactive)
  kinfer launch [agent]        start Claude Code or Codex talking to kinfer
  kinfer ps                    show which model is loaded right now
  kinfer stop                  stop the background daemon run started
  kinfer plan <model>          what -slots and -ctx to serve it with
  kinfer serve                 serve models over HTTP: chat, and speech and pictures behind the same address
  kinfer worker                lend this machine's GPU to the Mac at the other end of a Thunderbolt cable
  kinfer install [serve flags] keep serve running: at login, and after a crash (macOS)
  kinfer uninstall             stop it and remove the service
  kinfer fit                   what this machine can actually run
  kinfer can-run <hf-repo>     whether a model on Hugging Face will run here
  kinfer selftest [model]      run a small model on the GPU and the CPU, and check the answers
  kinfer gpu                   GPU backends off a Mac: install cuda or rocm, use, remove
  kinfer version               this build, and the llama.cpp inside it

Examples:
  kinfer pull Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
  kinfer pull mlx-community/Qwen3.8-27B-4bit  # served on MLX (macOS 26.2 or later)
  kinfer run qwen                        # interactive, model stays warm
  kinfer run qwen "explain merkle trees" # one shot, same warm model
  kinfer launch claude -model qwen3.8    # Claude Code on a local model (or codex, pi, hermes, openclaw)
  kinfer worker -on jackysub             # lend the GPU of the Mac at the other end of the cable
  kinfer serve -addr :11500

run starts a background daemon on first use and reuses it afterwards, so the
model is loaded once rather than once per command. kinfer ps shows what it is
holding; -local skips the daemon and loads in-process instead. A model that
does not fit this GPU borrows a kinfer worker that answers over a Thunderbolt
cable, if there is one; -peers none (or KINFER_PEERS=none) keeps it here.
`

func main() {
	if len(os.Args) < 2 {
		fmt.Print(usage)
		os.Exit(2)
	}

	// Free GPU memory means what the whole GPU has left. Metal counts a
	// process's own allocations only, so a worker offered memory its
	// machine's apps held (V4.1 from the box, 12 layers on the MacBook Pro
	// paged every token: 2.3 tokens a second), and serve placed a model as if
	// they held none: Flash-Next on the MacBook Pro took 37.7 of the GPU's
	// 40 GiB beside 8 GiB of a browser, Teams and the rest, and its first
	// reply failed with Insufficient Memory. The patched llama.cpp reads the
	// GPU's own count instead (patch 0004); GGML_METAL_FREE_DEVICE=0 turns it
	// off.
	if os.Getenv("GGML_METAL_FREE_DEVICE") == "" {
		os.Setenv("GGML_METAL_FREE_DEVICE", "1")
	}

	// /api/version is the release's numbers only: Ollama's clients compare
	// it as a version, and an internal build's -dev.1 is no part of that.
	if v := strings.TrimPrefix(version, "v"); v != "dev" {
		if i := strings.IndexAny(v, "-+"); i > 0 {
			v = v[:i]
		}
		server.Version = v
	}

	var err error
	switch os.Args[1] {
	case "version", "-version", "--version":
		err = cmdVersion()
	case "pull":
		err = cmdPull(os.Args[2:])
	case "list", "ls":
		err = cmdList(os.Args[2:])
	case "rm", "remove":
		err = cmdRemove(os.Args[2:])
	case "run":
		err = cmdRun(os.Args[2:])
	case "launch":
		err = cmdLaunch(os.Args[2:])
	case "stop":
		err = cmdStop(os.Args[2:])
	case "ps":
		err = cmdPS(os.Args[2:])
	case "serve":
		err = cmdServe(os.Args[2:])
	case "service", "services":
		err = cmdService(os.Args[2:])
	case "worker":
		err = cmdWorker(os.Args[2:])
	case "install":
		err = cmdInstall(os.Args[2:])
	case "uninstall":
		err = cmdUninstall(os.Args[2:])
	case "fit":
		err = cmdFit(os.Args[2:])
	case "plan":
		err = cmdPlan(os.Args[2:])
	case "can-run":
		err = cmdCanRun(os.Args[2:])
	case "gpu":
		err = cmdGPU(os.Args[2:])
	case "selftest":
		err = cmdSelftest(os.Args[2:])
	case "selftest-run":
		err = cmdSelftestRun(os.Args[2:])
	case "gpu-probe":
		err = cmdGPUProbe(os.Args[2:])
	case "-h", "--help", "help":
		fmt.Print(usage)
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n%s", os.Args[1], usage)
		os.Exit(2)
	}

	if err != nil {
		fmt.Fprintf(os.Stderr, "kinfer: %v\n", err)
		os.Exit(1)
	}
}

func cmdList(args []string) error {
	fs := flag.NewFlagSet("list", flag.ExitOnError)
	own := fs.Bool("own", false, "only models in kinfer's own directory")
	if err := fs.Parse(args); err != nil {
		return err
	}

	st, err := store.Open()
	if err != nil {
		return err
	}

	list := st.All
	if *own {
		list = st.List
	}
	models, err := list()
	if err != nil {
		return err
	}
	unfinished, err := st.Unfinished()
	if err != nil {
		return err
	}
	if len(models) == 0 && len(unfinished) == 0 {
		fmt.Println("no models yet — kinfer pull Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M")
		return nil
	}

	fmt.Printf("%-44s %10s  %-12s %s\n", "NAME", "SIZE", "MODIFIED", "SOURCE")
	for _, m := range models {
		source := string(m.Source)
		if m.Format == "safetensors" {
			source += ", MLX"
		}
		if m.EditOf != "" {
			source += ", edit of " + m.EditOf
		}
		fmt.Printf("%-44s %10s  %-12s %s\n",
			m.Name, store.HumanSize(m.Size), humanTime(m.Modified), source)
	}
	// What a stopped pull left takes room like a model and loads like none;
	// shown here, it gets finished or removed rather than forgotten.
	for _, u := range unfinished {
		state := "unfinished pull"
		if u.Total > 0 {
			state = fmt.Sprintf("unfinished pull, %.0f%%", float64(u.Size)/float64(u.Total)*100)
		}
		fmt.Printf("%-44s %10s  %-12s %s\n",
			u.Name, store.HumanSize(u.Size), humanTime(u.Modified), state)
	}
	if len(unfinished) > 0 {
		fmt.Println("\nan unfinished pull goes on when run again; kinfer rm <name> deletes what it left")
	}
	return nil
}

func cmdRemove(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: kinfer rm <model>")
	}
	st, err := store.Open()
	if err != nil {
		return err
	}
	for _, name := range args {
		if err := st.Remove(name); err != nil {
			return err
		}
		fmt.Printf("removed %s\n", name)
	}
	return nil
}

func cmdRun(args []string) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	ngl := fs.Int("ngl", 99, "layers to offload to GPU (0 = CPU only)")
	nCtx := fs.Int("ctx", 0, "context size in tokens (0 = sized to the model and this machine)")
	system := fs.String("system", "", "system prompt")
	maxTok := fs.Int("n", 0, "maximum tokens to generate (0 = until the model stops, as `ollama run` does)")
	addr := fs.String("addr", defaultAddr, "daemon address")
	keepAlive := fs.Duration("keepalive", 5*time.Minute, "how long the daemon keeps an idle model loaded")
	local := fs.Bool("local", false, "load the model in this process instead of using a daemon")
	stats := fs.Bool("stats", true, "after each reply, how fast the prompt was read and the reply made (on stderr)")
	// By default the daemon borrows a worker over the Thunderbolt cable for a
	// model that does not fit here, and keeps the rest here (-peers auto).
	// KINFER_PEERS says otherwise once for the machine, -peers for one run.
	peers, asked, peersFlag := []string{"auto"}, false, false
	if v := os.Getenv("KINFER_PEERS"); v != "" {
		p, err := parsePeers(v)
		if err != nil {
			return fmt.Errorf("KINFER_PEERS: %w", err)
		}
		peers, asked = p, true
	}
	fs.Func("peers", "where the daemon borrows GPUs for a model that does not fit here: auto = the kinfer workers that answer over the Thunderbolt cable, none = this machine alone, or workers' host:port, comma-separated (default auto, or $KINFER_PEERS)", func(v string) (err error) {
		peers, err = parsePeers(v)
		asked, peersFlag = true, true
		return err
	})
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: kinfer run <model> [prompt]")
	}

	model := fs.Arg(0)
	rest := fs.Args()[1:]

	// Everything after the model name is the prompt, verbatim — a prompt is
	// allowed to contain anything, including text that looks like a flag. The
	// cost is that trailing flags are NOT parsed: Go's flag package stops at
	// the first positional argument, so `run qwen "hi" -n 20` would quietly ask
	// the model about "-n 20". Refuse that instead of asking a question nobody
	// typed. Quoted prompts are unaffected: "what does -n mean" is one argument
	// and never equals "-n".
	if bad := strayFlag(fs, rest); bad != "" {
		return fmt.Errorf("%s looks like a flag but comes after the model name, "+
			"so it would be sent to the model as text\n"+
			"       put flags first: kinfer run %s <model> [prompt]", bad, bad)
	}
	prompt := strings.Join(rest, " ")

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	if *local {
		if peersFlag && len(peers) > 0 {
			return fmt.Errorf("-peers needs the daemon: the model loads in it, not in this process; drop -local")
		}
		return runLocal(ctx, model, prompt, *system, *ngl, *nCtx, *maxTok)
	}

	base, err := ensureDaemon(*addr, *ngl, *nCtx, *keepAlive, peers, asked)
	if err != nil {
		return err
	}

	// The model is loaded before the prompt, as `ollama run` does, and the
	// line says which engine took it, where its weights are and how fast it
	// has written on this machine: the same model through kinMetal and through
	// llama.cpp with experts in host memory differ several times over.
	var note string
	if *stats {
		if l, err := loadModel(ctx, base, model); err == nil {
			note = l.line(model, time.Now())
		} else if ctx.Err() != nil {
			return ctx.Err()
		}
	}

	if prompt == "" {
		stop() // the REPL takes Ctrl-C a reply at a time
		return repl(base, model, *system, *maxTok, *stats, note)
	}
	printNote(note)

	var msgs []clientMsg
	if *system != "" {
		msgs = append(msgs, clientMsg{Role: "system", Content: *system})
	}
	msgs = append(msgs, clientMsg{Role: "user", Content: prompt})

	_, st, err := streamChat(ctx, base, model, msgs, *maxTok, os.Stdout)
	fmt.Println()
	if *stats && err == nil {
		printStats(st)
	}
	return err
}

// strayFlag returns the first argument that names a flag this command defines.
func strayFlag(fs *flag.FlagSet, args []string) string {
	defined := map[string]bool{}
	fs.VisitAll(func(f *flag.Flag) { defined[f.Name] = true })
	for _, a := range args {
		name := strings.TrimLeft(a, "-")
		if name == a || name == "" {
			continue // not flag-shaped
		}
		if i := strings.IndexByte(name, '='); i >= 0 {
			name = name[:i]
		}
		if defined[name] {
			return a
		}
	}
	return ""
}

// runLocal loads the model in this process — no daemon, nothing left running.
//
// Kept because it is the only way to get llama.cpp's own stderr in front of
// you, which is what you want when the question is "why did this model fail to
// load" rather than "what does this model say".
func runLocal(ctx context.Context, model, prompt, system string, ngl, nCtx, maxTok int) error {
	if prompt == "" {
		return fmt.Errorf("-local needs a prompt (interactive mode requires the daemon)")
	}

	st, err := store.Open()
	if err != nil {
		return err
	}
	path, err := st.Resolve(model)
	if err != nil {
		return err
	}

	eng, err := engine.Open(path, engine.Options{GPULayers: ngl, ContextSize: nCtx, Projector: st.ProjectorFor(path)})
	if err != nil {
		return err
	}
	defer eng.Close()

	var msgs []chat.Message
	if system != "" {
		msgs = append(msgs, chat.Message{Role: "system", Content: system})
	}
	msgs = append(msgs, chat.Message{Role: "user", Content: prompt})

	params := engine.DefaultGenParams()
	params.MaxTokens = maxTok

	_, err = eng.Chat(ctx, msgs, params, func(frag string) { fmt.Print(frag) })
	fmt.Println()
	return err
}

// cmdPS reports what the daemon currently holds. It never starts one: "nothing
// is loaded" and "no daemon is running" are different answers, and conflating
// them would hide the case where a daemon died.
func cmdPS(args []string) error {
	fs := flag.NewFlagSet("ps", flag.ExitOnError)
	addr := fs.String("addr", defaultAddr, "daemon address")
	if err := fs.Parse(args); err != nil {
		return err
	}

	base := daemonURL(*addr)
	if !daemonAlive(base) {
		fmt.Printf("no kinfer daemon on %s\n", *addr)
		return nil
	}

	resp, err := kinferClient(30 * time.Second).Get(base + "/api/ps")
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	var out struct {
		Models []struct {
			Name      string     `json:"name"`
			Size      int64      `json:"size"`
			ExpiresAt *time.Time `json:"expires_at"`
			Engine    string     `json:"engine"`
			Where     string     `json:"engine_where"`
		} `json:"models"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return err
	}
	if len(out.Models) == 0 {
		fmt.Printf("daemon on %s — no model loaded\n", *addr)
		return nil
	}

	fmt.Printf("%-44s %10s  %-12s %s\n", "NAME", "SIZE", "UNTIL", "ENGINE")
	for _, m := range out.Models {
		engine := m.Engine
		if m.Where != "" {
			engine += ", " + m.Where
		}
		until := "no expiry"
		if m.ExpiresAt != nil {
			if d := time.Until(*m.ExpiresAt); d > 0 {
				until = d.Round(time.Second).String()
			} else {
				until = "expiring"
			}
		}
		fmt.Printf("%-44s %10s  %-12s %s\n", m.Name, store.HumanSize(m.Size), until, engine)
	}
	return nil
}

// serveOpts is everything `kinfer serve` takes from the command line. It is a
// struct so that `kinfer install` can run the same flag set over the arguments
// it is about to record, and refuse a typo before launchd meets it.
type serveOpts struct {
	addr            string
	ngl, nCtx       int
	slots, queue    int
	prefix          prefixFlag
	maxGen, maxWait time.Duration
	keepAlive       time.Duration
	watchdog        time.Duration
	flex            bool
	batch           int
	peers           []string
	split           []float32
	hostExperts     int
	moeCache        int
	place           bool
	kvCache         string
	draft           int
	speech          string
	autoPull        bool
	speechAddrs     map[string]string
	runners         bool
}

// prefixFlag is -prefix: "auto", "off", or a number of pool entries. Its value
// is the engine's convention — 0 auto, negative off, n > 0 exactly n.
//
// It was an int where 0 meant "sized with the rest" and -1 meant off. Read
// cold, 0 says none: on the box, `-ctx 16384 -slots 4 -prefix 0` was typed to
// turn the pool off, and sized it at four entries of 16384 tokens instead —
// 0.0 GiB left, and the first request failed in llama.cpp (code -3). So the
// flag takes words, 0 means what it looks like, and -1 still means off for the
// installs that recorded it.
type prefixFlag int

func (p *prefixFlag) String() string {
	switch {
	case *p == 0:
		return "auto"
	case *p < 0:
		return "off"
	default:
		return strconv.Itoa(int(*p))
	}
}

func (p *prefixFlag) Set(v string) error {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "auto":
		*p = 0
		return nil
	case "off", "none", "no", "false":
		*p = -1
		return nil
	}
	n, err := strconv.Atoi(strings.TrimSpace(v))
	if err != nil {
		return fmt.Errorf(`want "auto", "off", or a number of entries`)
	}
	if n <= 0 {
		*p = -1 // zero entries is no pool; -1 was the old way of saying so
	} else {
		*p = prefixFlag(n)
	}
	return nil
}

// parsePeers reads a -peers list, host:port comma-separated; "" and "none" are
// none, and "auto" — alone — is the workers that answer over the Thunderbolt
// cable when a model needs them (engine.Options.FindPeers), kept as ["auto"].
func parsePeers(v string) ([]string, error) {
	switch strings.TrimSpace(v) {
	case "", "none":
		return nil, nil
	case "auto":
		return []string{"auto"}, nil
	}
	var peers []string
	for _, p := range strings.Split(v, ",") {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if _, _, err := net.SplitHostPort(p); err != nil {
			return nil, fmt.Errorf("%q is not host:port, auto or none", p)
		}
		peers = append(peers, p)
	}
	return peers, nil
}

// isAuto is a peers list that says to find them.
func isAuto(peers []string) bool { return len(peers) == 1 && peers[0] == "auto" }

// check is what serve refuses among flags that parse one by one.
func (o *serveOpts) check() error {
	switch o.speech {
	case server.SpeechAuto, server.SpeechKeep, server.SpeechOff:
	default:
		return fmt.Errorf("-speech is auto, keep or off, not %q", o.speech)
	}
	if len(o.speechAddrs) > 0 && o.speech == server.SpeechOff {
		return fmt.Errorf("-speech-addr answers speech in runners, which -speech off has none of")
	}
	if isAuto(o.peers) && len(o.split) > 0 {
		return fmt.Errorf("-split shares the layers among peers named by hand, not -peers auto")
	}
	return checkCacheType(o.kvCache)
}

// runnerFlags are the serve flags a chat model's runner takes from this
// server's: all but the address, speech, keep-alive and runner ones, which
// are this server's own.
func runnerFlags(fs *flag.FlagSet, args []string) []string {
	own := map[string]bool{"addr": true, "speech": true, "speech-addr": true, "auto-pull": true, "keepalive": true, "runners": true}
	var out []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "-") || a == "-" || a == "--" {
			continue
		}
		name := strings.TrimLeft(a, "-")
		inline := false
		if k, _, ok := strings.Cut(name, "="); ok {
			name, inline = k, true
		}
		takesNext := false
		if f := fs.Lookup(name); f != nil && !inline {
			b, isBool := f.Value.(interface{ IsBoolFlag() bool })
			takesNext = !isBool || !b.IsBoolFlag()
		}
		if !own[name] {
			out = append(out, a)
			if takesNext && i+1 < len(args) {
				out = append(out, args[i+1])
			}
		}
		if takesNext {
			i++
		}
	}
	return out
}

// checkCacheType refuses a -kv-cache other than the two kinfer sizes for.
func checkCacheType(v string) error {
	if v != "q8_0" && v != "f16" {
		return fmt.Errorf("-kv-cache is q8_0 or f16, not %q", v)
	}
	return nil
}

func serveFlags(h flag.ErrorHandling) (*flag.FlagSet, *serveOpts) {
	o := &serveOpts{}
	fs := flag.NewFlagSet("serve", h)
	fs.StringVar(&o.addr, "addr", ":11500", "listen address")
	fs.IntVar(&o.ngl, "ngl", 99, "layers to offload to GPU (0 = CPU only)")
	fs.IntVar(&o.nCtx, "ctx", 0, "context size per conversation, in tokens (0 = sized to each model as it loads; with -slots, the context Ollama would give one request, shared by the slots)")
	fs.IntVar(&o.slots, "slots", 0, "conversations served at once (0 = 8, or fewer if memory is tight; use 8, 16, 64 or 128 — never 17-48)")
	fs.Var(&o.prefix, "prefix", "prompt prefixes kept resident so repeat requests skip prefilling them: auto (sized to the memory the slots leave), off, or a number")
	fs.IntVar(&o.queue, "queue", engine.DefaultMaxQueue, "requests that may wait for a slot before the server answers 503")
	fs.DurationVar(&o.maxGen, "max-gen", engine.DefaultMaxGenerate, "wall-clock limit on one reply (0 removes the limit)")
	fs.DurationVar(&o.maxWait, "max-wait", engine.DefaultMaxWait, "how long a request may queue before being refused (0 removes the limit)")
	fs.DurationVar(&o.keepAlive, "keepalive", 5*time.Minute, "unload an idle model after this long (0 = never)")
	fs.DurationVar(&o.watchdog, "watchdog", 10*time.Minute, "end a process whose model has not moved for this long with requests on it, or whose own address has stopped answering, so that it is started again: a runner by the next request, the server by launchd or whatever keeps it up (0 = never)")
	fs.IntVar(&o.batch, "batch", 0, "prompt tokens the GPU reads in one pass, up to 8192 (0 = sized the way Ollama sizes it: 2048, 1024 or 512 by context and memory; 2048 with -host-experts unless memory is short)")
	fs.BoolVar(&o.flex, "flex", true, "give a prompt too long for a slot a longer one: fewer slots, the same tokens, while it runs (false = keep the layout)")
	fs.IntVar(&o.hostExperts, "host-experts", 0, "a mixture of experts' routed experts stay in host memory, mapped from the file, for this many of the first layers (-1 = every layer; 0 = as many as -place decides, none for a model that fits)")
	fs.IntVar(&o.moeCache, "moe-cache", 0, "MiB of GPU memory caching the host experts in use, so only a miss is copied (0 = what -place decides, none for a model that fits)")
	fs.IntVar(&o.draft, "draft", 0, "tokens drafted a step with a model's MTP head, for one pass to check — the model's own reply, sooner (0 = 4 for a dense model with a head, 1 for a mixture of experts, none when its experts are in host memory; on MLX 5 while a reply writes alone, none under 4 GB of weights; -1 = none)")
	fs.StringVar(&o.kvCache, "kv-cache", "f16", "what the attention cache is kept in: f16, or q8_0 — about half the memory, so twice the context per conversation, and decode up to a seventh slower at long contexts (a model q8_0 does not suit stays f16: the DeepSeek family, and heads it does not divide)")
	fs.BoolVar(&o.place, "place", true, "when a mixture of experts does not fit the GPU, keep as many layers' experts in host memory as it must, with a GPU cache for the ones in use, unless -host-experts or -moe-cache say otherwise; with -peers and no -split, give the peers only the layers that do not fit here (false = load it whole, and let llama.cpp split by free memory)")
	fs.StringVar(&o.speech, "speech", server.SpeechAuto, "speech behind this address: auto = a speech model starts in a process of its own on the first request for it and stops once idle as long as -keepalive; keep = the default speech models start with the server and stay; off = speech is served in this process, one model at a time with the rest")
	fs.BoolVar(&o.autoPull, "auto-pull", true, "fetch this machine's default speech or picture model the first time one is asked for and is not here (Qwen3-ASR 2.5 GB, Qwen3-TTS 1.8 GB, Qwen3-TTS VoiceDesign 2.9 GB, Z-Image-Turbo 11.0 GB); the request is answered 503 with how far it has got (false = answer 404 saying what to pull)")
	fs.BoolVar(&o.runners, "runners", true, "each model in a process of its own, as Ollama runs them: a model that crashes takes only its own down, one unloaded gives back all its memory, and before one starts the others nothing is using make room for it (false = chat models in this process, one at a time, as v0.6.0)")
	fs.Func("speech-addr", "also answer one kind of speech at an address of its own, in the Python audio service's API (/transcribe, /synthesize, /voices) as well as OpenAI's, the model this server chooses for the kind: kind=address pairs, comma-separated, the kinds asr, tts and design (Qwen3-TTS VoiceDesign, a voice told in words) — asr=:8100,tts=:8101,design=:8102 takes the box's old ports (default none)", func(v string) (err error) {
		o.speechAddrs, err = server.ParseSpeechAddrs(v)
		return err
	})
	fs.Func("peers", "kinfer workers on other machines (host:port, comma-separated) whose GPUs take the first layers of each model; auto = those that answer over the Thunderbolt cable, for a model that does not fit here (default none)", func(v string) (err error) {
		o.peers, err = parsePeers(v)
		return err
	})
	fs.Func("split", "each device's share of the layers, comma-separated: every peer's, then this machine's (default: the peers take only what does not fit here; with -place=false, by free memory)", func(v string) error {
		o.split = nil
		for _, f := range strings.Split(v, ",") {
			x, err := strconv.ParseFloat(strings.TrimSpace(f), 32)
			if err != nil || x < 0 {
				return fmt.Errorf("%q is not a share", f)
			}
			o.split = append(o.split, float32(x))
		}
		return nil
	})
	return fs, o
}

func cmdServe(args []string) error {
	fs, o := serveFlags(flag.ExitOnError)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("serve takes no arguments; %q was one", fs.Arg(0))
	}

	if err := o.check(); err != nil {
		return err
	}
	findPeers := isAuto(o.peers)
	if findPeers {
		o.peers = nil
	}
	st, err := store.Open()
	if err != nil {
		return err
	}
	srv := server.New(st, engine.Options{
		GPULayers: o.ngl, ContextSize: o.nCtx, Slots: o.slots, PrefixSlots: int(o.prefix),
		MaxQueue: o.queue, MaxGenerate: noLimit(o.maxGen), MaxWait: noLimit(o.maxWait),
		FixedLayout: !o.flex, Batch: o.batch, Peers: o.peers, FindPeers: findPeers, Split: o.split,
		HostExperts: o.hostExperts, MoeCache: o.moeCache, NoPlace: !o.place, CacheType: o.kvCache,
		Draft: o.draft,
	})
	srv.SetKeepAlive(o.keepAlive)
	srv.SetSpeech(o.speech, o.autoPull, o.addr)
	srv.SetSpeechAddrs(o.speechAddrs)
	runner := os.Getenv("KINFER_RUNNER") != ""
	if runner {
		srv.SetRunner()
	}
	if o.runners && !runner {
		srv.SetChatRunners(runnerFlags(fs, args))
		// This server loads no model, but reads what the GPU has free to make
		// room for the ones its runners load: llama.cpp's devices tell it.
		if dir, err := nativelib.Prepare(); err != nil {
			log.Printf("runners: llama.cpp is not here (%v); runners start without room made for them", err)
		} else if err := llama.Bind(dir); err != nil {
			log.Printf("runners: llama.cpp did not bind (%v); runners start without room made for them", err)
		}
	}
	defer srv.Close()

	models, _ := st.List()
	fmt.Printf("kinfer serving on %s — %d model(s) in %s\n", o.addr, len(models), st.Root())
	switch {
	case o.slots > 0 && o.nCtx <= 0 && o.flex:
		fmt.Printf("  %d slots sharing a context sized to each model as it loads — what Ollama would give one request, as far as memory allows; one long prompt can have all of it\n", o.slots)
	case o.slots > 0 && o.nCtx > 0:
		fmt.Printf("  %d slots × %d tokens — conversations share one forward pass\n", o.slots, o.nCtx)
		if o.flex && o.slots > 1 {
			fmt.Printf("  a prompt too long for one takes fewer, longer slots while it runs; -flex=false keeps the layout\n")
		}
	default:
		fmt.Printf("  slots and context are sized to each model as it loads — the sizing line says what it chose\n")
	}
	if o.prefix > 0 {
		fmt.Printf("  up to %d prefix slots — a repeated system prompt is prefilled once\n", o.prefix)
	}
	fmt.Printf("  Ollama API : POST %s/api/chat        GET %s/api/tags\n", o.addr, o.addr)
	fmt.Printf("  OpenAI API : POST %s/v1/chat/completions\n", o.addr)
	fmt.Printf("  Anthropic  : POST %s/v1/messages          (Claude Code)\n", o.addr)
	fmt.Printf("  Responses  : POST %s/v1/responses         (Codex)\n", o.addr)
	fmt.Printf("  Speech     : POST %s/v1/audio/transcriptions   %s/v1/audio/speech\n", o.addr, o.addr)
	fmt.Printf("  Pictures   : POST %s/v1/images/generations\n", o.addr)
	if o.runners && !runner {
		fmt.Printf("  Models     : each in a process of its own, room made for each as it loads (-runners=false: chat in this one)\n")
	}
	switch o.speech {
	case server.SpeechAuto:
		fmt.Printf("               each speech model in a process of its own, on first use, stopped once idle")
	case server.SpeechKeep:
		fmt.Printf("               the default speech models in processes of their own, started now and kept")
	default:
		fmt.Printf("               in this process, one model at a time with the rest")
	}
	if o.speech != server.SpeechOff && o.autoPull {
		fmt.Printf("; a default one missing is fetched (-auto-pull=false stops that)")
	}
	fmt.Printf("\n")
	for _, kind := range []string{"asr", "tts", "design"} {
		if a := o.speechAddrs[kind]; a != "" {
			api := map[string]string{"asr": "/transcribe", "tts": "/synthesize, /voices", "design": "/synthesize"}[kind]
			fmt.Printf("  %-11s: %s — the Python audio service's API too (%s)\n", map[string]string{"asr": "Hearing", "tts": "Speaking", "design": "Voice design"}[kind], a, api)
		}
	}
	fmt.Printf("\n")
	fmt.Printf("  point LocalKin at it by setting a soul's brain.endpoint to %s\n\n", o.addr)

	httpSrv := &http.Server{
		Addr:    o.addr,
		Handler: srv.Handler(),
		// No write timeout: generation can legitimately run for minutes, and a
		// deadline here would sever a reply mid-sentence.
		ReadHeaderTimeout: 10 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if runner {
		// A runner ends with the server that started it, however that ends:
		// its stdin is that server's, and closes with it.
		go func() { io.Copy(io.Discard, os.Stdin); stop() }()
	}

	// Closed the orderly way: see server.OrderlyListener for the replies the
	// box lost when they were not.
	l, err := net.Listen("tcp", o.addr)
	if err != nil {
		return err
	}
	srv.Watch(ctx, l.Addr().String(), o.watchdog)
	errCh := make(chan error, 1)
	go func() {
		if err := httpSrv.Serve(server.OrderlyListener(l)); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
	}()
	srv.ServeSpeechAddrs()
	if o.speech == server.SpeechKeep {
		go srv.PrepareSpeech()
	}
	// The other programs on this machine the services file names: watched,
	// or adopted and run from here (internal/services). Not in a runner.
	if !runner {
		mgr := services.NewManager(services.DefaultPath())
		mgr.Skip = l.Addr().String()
		srv.SetServices(mgr)
		if err := mgr.Start(); err != nil {
			log.Printf("services: %v", err)
		} else {
			defer mgr.Close()
		}
	}

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		fmt.Println("\nshutting down…")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return httpSrv.Shutdown(shutdownCtx)
	}
}

// cmdFit reports what this machine can run, and marks which installed models
// are within reach.
func cmdFit(args []string) error {
	info := hardware.Detect()
	rec := hardware.Recommend(info)

	fmt.Printf("Machine\n  %s\n\n", info)

	if rec.Best == nil {
		fmt.Println("Could not size a recommendation for this machine.")
	} else {
		fmt.Printf("Recommended\n")
		fmt.Printf("  %s at %s  (~%s, %s)\n",
			rec.Best.Label(), rec.Best.Quant, store.HumanSize(rec.Best.EstBytes), rec.Best.Comfort)
		fmt.Printf("  kinfer pull %s\n\n", rec.Best.Example)

		if len(rec.Options) > 1 {
			fmt.Printf("Also fits\n")
			for _, o := range rec.Options {
				if rec.Best != nil && o.Params == rec.Best.Params {
					continue
				}
				fmt.Printf("  %-6s %9s  %s\n", o.Label(), store.HumanSize(o.EstBytes), o.Comfort)
			}
			fmt.Println()
		}
	}

	fmt.Printf("Backend\n  %s — %s\n\n", rec.Backend, rec.BackendNote)

	// Judge what is already installed against the same budget.
	if st, err := store.Open(); err == nil {
		if models, err := st.List(); err == nil && len(models) > 0 {
			fmt.Printf("Installed\n")
			for _, m := range models {
				// Judged by what it takes in memory: a table llama.cpp reads
				// from disk as needed does not count against the budget.
				resident, note := m.Size, ""
				if sh, err := store.ReadShape(m.Path); err == nil && sh.LazyBytes > 0 {
					resident = m.Size - sh.LazyBytes
					note = fmt.Sprintf("  (%s of it read from disk)", store.HumanSize(sh.LazyBytes))
				}
				fmt.Printf("  %-44s %9s  %s%s\n", m.Name, store.HumanSize(resident), rec.Fits(resident), note)
			}
			fmt.Println()
		}
	}

	if len(rec.Notes) > 0 {
		fmt.Printf("Notes\n")
		for _, n := range rec.Notes {
			fmt.Printf("  · %s\n", n)
		}
	}
	return nil
}

func humanTime(t time.Time) string {
	d := time.Since(t)
	switch {
	case d < time.Minute:
		return "just now"
	case d < time.Hour:
		return fmt.Sprintf("%d minutes ago", int(d.Minutes()))
	case d < 24*time.Hour:
		return fmt.Sprintf("%d hours ago", int(d.Hours()))
	default:
		return fmt.Sprintf("%d days ago", int(d.Hours()/24))
	}
}

// noLimit translates the command line's way of removing a limit into the
// package's.
//
// They differ because they answer different questions. engine.Options is a Go
// struct whose zero value has to mean "I did not set this", so a limit is
// removed there with a negative. A flag always has a value — its default is
// already the default — so on the command line 0 can mean what an operator
// expects it to mean, and "-max-gen 0" is how you say no limit.
//
// Writing "-max-gen -1" would not have worked in any case: Go parses a duration
// and "-1" has no unit, so the flag package prints an error and exits. Which it
// did, into a log nobody was reading, and cost an afternoon's confusion over a
// server that would not start.
func noLimit(d time.Duration) time.Duration {
	if d == 0 {
		return -1
	}
	return d
}
