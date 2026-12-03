package server

import (
	"encoding/json"
	"errors"
	"log"
	"time"
)

// ─── loaded again when there is room ─────────────────────────────────────────
//
// A model loaded while something else holds the GPU makes do with what is
// left: kinMetal stands back for llama.cpp, or a mixture of experts leaves
// layers' experts in host memory. It used to stay so for as long as it was
// loaded, and a model in constant use is never unloaded: on the Mac Studio a
// training that ended in the night left ornith at a third of its speed until
// its process was ended by hand, half a day later.
//
// So a runner says what it wants of the GPU (Kind.Wants), and this server,
// which knows what the runner itself holds, looks now and then whether what is
// free and what the runner would give back come to that. Once they have for a
// while, the runner is replaced: requests that arrive wait, those it is
// answering finish, and the model is loaded anew.

var (
	// renewEvery is how often room is looked for, and renewSteady how many
	// looks in a row must find it: what something else lets go of for a moment
	// it may take again.
	renewEvery  = 30 * time.Second
	renewSteady = 3

	// renewDrain is how long a runner may take to finish what it is
	// answering. Requests wait meanwhile, so one with a long reply under way
	// is left alone, and tried again later.
	renewDrain = 3 * time.Minute

	// renewAgain is the wait after a try that did not help, doubled each
	// time, and renewTries how many there are.
	renewAgain = 10 * time.Minute
	renewTries = 4
)

// renewSlack is what must be free beyond what the model wants: loading it
// again only to fall short a second time costs the load and gains nothing.
const renewSlack = 1 << 30

// wants is what r's model wants of the GPU beyond what it was loaded with,
// or 0.
func wants(r *runner) uint64 {
	b, err := runnerGet(r, "/api/ps")
	if err != nil {
		return 0
	}
	var ps struct {
		Models []struct {
			Wants uint64 `json:"wants"`
		} `json:"models"`
	}
	json.Unmarshal(b, &ps)
	for _, m := range ps.Models {
		if m.Wants > 0 {
			return m.Wants
		}
	}
	return 0
}

// watchRoom has r loaded again once there is room for what it wants. It ends
// with r, or when it has been tried renewTries times.
func (s *Server) watchRoom(r *runner) {
	want := wants(r)
	if want == 0 {
		return
	}
	fits := func() bool {
		free, _, ok := gpuMemory()
		return ok && free+r.held >= want+renewSlack
	}
	if r.renewals > 0 {
		log.Printf("runner: %s was loaded again and still has less of the GPU than the %s it wants", logName(r.path), gb(want))
	} else {
		log.Printf("runner: %s has less of the GPU than the %s it wants: it is loaded again when there is room", logName(r.path), gb(want))
	}
	for r.renewals < renewTries {
		if r.renewals > 0 && !r.lives(renewAgain<<(r.renewals-1)) {
			return
		}
		for steady := 0; steady < renewSteady; {
			if !r.lives(renewEvery) {
				return
			}
			if fits() {
				steady++
			} else {
				steady = 0
			}
		}
		gone, tried := s.runners.renew(r, fits)
		if gone {
			return // the runner after it is watched in its own turn
		}
		if tried {
			r.renewals++
		}
	}
	log.Printf("runner: %s stays as it is until it is next unloaded", logName(r.path))
}

// lives waits for d and reports whether r's process is still there.
func (r *runner) lives(d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-r.p.done:
		return false
	case <-t.C:
		return true
	}
}

// launch starts a runner for path and measures what it took of the GPU, its
// model loaded. Called with rs.starting.
func (rs *runnerSet) launch(path string, chat bool) (p *proc, held uint64, err error) {
	if !chat || rs.onUp == nil {
		p, err = rs.start(path, chat)
		return p, 0, err
	}
	before, _, known := gpuMemory()
	p, err = rs.start(path, chat)
	if err != nil || !known {
		return p, 0, err
	}
	if after, _, ok := gpuMemory(); ok && after < before {
		held = before - after
	}
	return p, held, nil
}

// renew replaces r by a fresh runner of its model, if fits still says there
// is room: requests that arrive meanwhile wait for the new one, those r is
// answering finish first. When they do not within renewDrain, r serves on:
// tried, and not gone. gone says r is no longer the model's runner.
func (rs *runnerSet) renew(r *runner, fits func() bool) (gone, tried bool) {
	rs.starting.Lock() // no other model starts meanwhile: each finds the memory the one before it took
	defer rs.starting.Unlock()
	if !fits() {
		return false, false
	}
	next := &runner{path: r.path, chat: r.chat, ready: make(chan struct{}), ask: r.ask, used: r.used, renewals: r.renewals + 1}
	rs.mu.Lock()
	if rs.closed || rs.byPath[r.path] != r || r.p.exited() {
		rs.mu.Unlock()
		return true, false
	}
	rs.byPath[r.path] = next
	if r.idle != nil {
		r.idle.Stop()
		r.idle = nil
	}
	rs.mu.Unlock()
	log.Printf("runner: there is room for %s: it is loaded again once it has finished what it is answering", logName(r.path))

	for deadline := time.Now().Add(renewDrain); ; time.Sleep(50 * time.Millisecond) {
		rs.mu.Lock()
		if r.inflight == 0 || rs.closed || r.p.exited() {
			rs.mu.Unlock()
			break
		}
		if time.Now().After(deadline) {
			rs.byPath[r.path] = r
			next.err = errors.New("not loaded again")
			close(next.ready) // those waiting look again, and find r
			rs.mu.Unlock()
			log.Printf("runner: %s is still answering after %v: it serves on as it is", logName(r.path), renewDrain)
			return false, true
		}
		rs.mu.Unlock()
	}
	free, _, known := gpuMemory()
	r.p.stop()
	if known {
		waitFreed(free)
	}
	rs.mu.Lock()
	closed := rs.closed
	rs.mu.Unlock()
	err := errors.New("the server is shutting down")
	var p *proc
	var held uint64
	if !closed {
		if rs.room != nil {
			rs.room(r.path)
		}
		p, held, err = rs.launch(r.path, r.chat)
	}
	rs.mu.Lock()
	next.p, next.held, next.err = p, held, err
	close(next.ready)
	if err != nil {
		if rs.byPath[next.path] == next {
			delete(rs.byPath, next.path)
		}
		rs.mu.Unlock()
		log.Printf("runner: %s was not loaded again: %v", logName(r.path), err)
		return true, true
	}
	rs.armIdle(next)
	rs.mu.Unlock()
	go rs.watch(next)
	if rs.onUp != nil {
		go rs.onUp(next)
	}
	return true, true
}
