package restore

import (
	"context"
	"errors"
	"fmt"
	"net"
	"path/filepath"
	"syscall"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/gateway"
	"github.com/TensorRails/warmctl/v2/internal/progress"
)

// Gate is a pod restore's gateway, open before the snapshot is pulled so
// that the pod's probes get an answer from the start: /health is 503 and
// every inference route refused until the restore admits.
type Gate struct {
	addr   net.Addr
	gw     *gateway.Gateway
	cancel context.CancelFunc
	done   chan struct{}
	err    error
}

// OpenGate listens on listen, with TLS from the first probe when t is set,
// and will forward to the agent's inference socket under runDir.
func OpenGate(listen string, t *gateway.TLS, runDir string, p *progress.Log) (*Gate, error) {
	if err := checkListen(listen); err != nil {
		return nil, err
	}
	l, err := net.Listen("tcp", listen)
	if err != nil {
		return nil, listenError(listen, err)
	}
	l = t.Listen(l)
	gw := gateway.New(filepath.Join(runDir, "io", "inference.sock"), firstToken(p))
	ctx, cancel := context.WithCancel(context.Background())
	g := &Gate{addr: l.Addr(), gw: gw, cancel: cancel, done: make(chan struct{})}
	go func() {
		g.err = gateway.Serve(ctx, l, gw, 30*time.Second)
		close(g.done)
	}()
	p.Printf("gateway on %s: not ready", t.URL(g.addr))
	return g, nil
}

// firstToken marks the first completion through the gateway. The time since the
// start includes the wait for somebody to ask; the request's own does not.
func firstToken(p *progress.Log) func(time.Duration) {
	return func(took time.Duration) {
		p.Marker("first host-gateway token %.1fs after start, %.2fs after its request", p.Elapsed(), took.Seconds())
	}
}

// CheckListen refuses an address the gateway could not take. A host restore
// opens it only once the engine is ready, after the pull; until then a client
// is refused, not kept waiting.
func CheckListen(listen string) error {
	l, err := net.Listen("tcp", listen)
	if err != nil {
		return listenError(listen, err)
	}
	return l.Close()
}

func listenError(listen string, err error) error {
	if errors.Is(err, syscall.EADDRINUSE) {
		return fmt.Errorf("--listen %s: the address is in use; choose another one", listen)
	}
	return fmt.Errorf("--listen %s: %w", listen, err)
}

// Addr is where the gate listens.
func (g *Gate) Addr() net.Addr { return g.addr }

// Close drains the admitted requests and stops listening.
func (g *Gate) Close() error {
	g.cancel()
	<-g.done
	return g.err
}
