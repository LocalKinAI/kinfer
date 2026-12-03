package server

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// renewServer is chatServer on a GPU of 8 GiB, of which something else holds
// other GiB, with a model's room looked for every 10 ms.
func renewServer(t *testing.T) (*Server, *chatFakes, *atomic.Int64) {
	t.Helper()
	srv, f := chatServer(t, 8)
	var other atomic.Int64
	inner := gpuMemory
	gpuMemory = func() (uint64, uint64, bool) {
		free, total, ok := inner()
		taken := uint64(other.Load()) << 30
		return free - min(free, taken), total, ok
	}
	oe, od, oa := renewEvery, renewDrain, renewAgain
	renewEvery, renewDrain, renewAgain = 10*time.Millisecond, 2*time.Second, 20*time.Millisecond
	// What watches the runners reads these: it has ended before they are put back.
	var watching sync.WaitGroup
	watch := srv.runners.onUp
	srv.runners.onUp = func(r *runner) { watching.Add(1); defer watching.Done(); watch(r) }
	t.Cleanup(func() {
		srv.Close()
		watching.Wait()
		renewEvery, renewDrain, renewAgain = oe, od, oa
	})
	return srv, f, &other
}

func askOnce(t *testing.T, srv *Server, model string) int {
	code, _, _ := do(t, srv, "POST", "/api/chat", "application/json", `{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`)
	return code
}

func until(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for i := 0; i < 300; i++ {
		if ok() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("never: %s", what)
}

// A model that wants more of the GPU than it was loaded with stays while there
// is no room, and is loaded again once there is: what it is answering is
// finished first, what arrives meanwhile waits, and never are two of it up.
func TestRenewedWhenThereIsRoom(t *testing.T) {
	srv, f, other := renewServer(t)
	other.Store(4)
	f.wants["alpha"] = 6 << 30
	hold := make(chan struct{})
	askOnce(t, srv, "alpha")
	time.Sleep(100 * time.Millisecond)
	if n := f.count("alpha"); n != 1 {
		t.Fatalf("started %d times without room", n)
	}

	f.mu.Lock()
	f.hold["alpha"] = hold
	f.mu.Unlock()
	codes := make(chan int, 2)
	go func() { codes <- askOnce(t, srv, "alpha") }()
	until(t, "the request in the runner", func() bool { f.mu.Lock(); defer f.mu.Unlock(); return len(f.bodies) == 2 })
	other.Store(0)
	time.Sleep(150 * time.Millisecond) // it is being drained
	go func() { codes <- askOnce(t, srv, "alpha") }()
	time.Sleep(100 * time.Millisecond)
	f.mu.Lock()
	if len(f.bodies) != 2 || f.started["alpha"] != 1 {
		t.Errorf("while one reply is under way: %d requests in the runner, %d started", len(f.bodies), f.started["alpha"])
	}
	f.hold["alpha"], f.wants["alpha"] = nil, 0
	f.mu.Unlock()
	close(hold)
	for range 2 {
		if c := <-codes; c != 200 {
			t.Errorf("answered %d", c)
		}
	}
	if n := f.count("alpha"); n != 2 || f.overlap {
		t.Errorf("started %d times, overlapping %v", n, f.overlap)
	}
	// What it has now is all it wants: it stays.
	time.Sleep(150 * time.Millisecond)
	if n := f.count("alpha"); n != 2 {
		t.Errorf("started %d times in the end", n)
	}
}

// One whose replies do not end in time serves on, the same process; the
// requests that waited go to it.
func TestRenewalGivesUpOnALongReply(t *testing.T) {
	srv, f, other := renewServer(t)
	renewDrain = 100 * time.Millisecond
	renewAgain = time.Hour
	other.Store(4)
	f.wants["alpha"] = 6 << 30
	askOnce(t, srv, "alpha")
	hold := make(chan struct{})
	f.mu.Lock()
	f.hold["alpha"] = hold
	f.mu.Unlock()
	codes := make(chan int, 2)
	go func() { codes <- askOnce(t, srv, "alpha") }()
	until(t, "the request in the runner", func() bool { f.mu.Lock(); defer f.mu.Unlock(); return len(f.bodies) == 2 })
	other.Store(0)
	time.Sleep(60 * time.Millisecond)
	go func() { codes <- askOnce(t, srv, "alpha") }()
	until(t, "the waiting request in the same runner", func() bool { f.mu.Lock(); defer f.mu.Unlock(); return len(f.bodies) == 3 })
	close(hold)
	for range 2 {
		if c := <-codes; c != 200 {
			t.Errorf("answered %d", c)
		}
	}
	if n := f.count("alpha"); n != 1 || !f.alive("alpha") {
		t.Errorf("started %d times, alive %v", n, f.alive("alpha"))
	}
}

// One that is loaded again and still has less is not loaded again for ever.
func TestRenewalsEnd(t *testing.T) {
	srv, f, _ := renewServer(t)
	f.wants["alpha"] = 6 << 30
	askOnce(t, srv, "alpha")
	until(t, "the last try", func() bool { return f.count("alpha") == 1+renewTries })
	time.Sleep(400 * time.Millisecond)
	if n := f.count("alpha"); n != 1+renewTries || !f.alive("alpha") {
		t.Errorf("started %d times, alive %v", n, f.alive("alpha"))
	}
	// Unloaded and asked for again, it starts afresh.
	if c := askOnce(t, srv, "alpha"); c != 200 {
		t.Errorf("answered %d", c)
	}
}

// A server closed while a runner is drained ends it, and starts no other.
func TestClosedWhileRenewing(t *testing.T) {
	srv, f, _ := renewServer(t)
	f.wants["alpha"] = 6 << 30
	askOnce(t, srv, "alpha")
	hold := make(chan struct{})
	f.mu.Lock()
	f.hold["alpha"] = hold
	f.mu.Unlock()
	code := make(chan int, 1)
	go func() { code <- askOnce(t, srv, "alpha") }()
	time.Sleep(300 * time.Millisecond)
	done := make(chan struct{})
	go func() { srv.Close(); close(done) }()
	time.Sleep(50 * time.Millisecond)
	close(hold)
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("Close did not return")
	}
	<-code
	if f.alive("alpha") {
		t.Error("a runner outlived the server")
	}
}
