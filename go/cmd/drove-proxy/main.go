package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/cleanunicorn/drove/go/internal/proxy"
)

const controlTokenEnv = "DROVE_PROXY_CONTROL_TOKEN"

// sourceDigest identifies the sources this binary was built from, so drove can
// spot an outdated copy. Builds set it with -ldflags "-X main.sourceDigest=...".
var sourceDigest string

func main() {
	var (
		listen        = flag.String("listen", "127.0.0.1:8080", "Address to listen on (host:port)")
		controlSocket = flag.String("control-socket", "", "Path to Python control plane Unix socket")
		controlURL    = flag.String("control-url", "", "HTTP URL of control plane (for tests)")
		tokenFlag     = flag.String("token", "", "Shared secret token for control plane requests (prefer "+controlTokenEnv+" env var)")
		readyFD       = flag.Int("ready-fd", -1, "Optional file descriptor to write the bound listen address once ready")
		showDigest    = flag.Bool("source-digest", false, "Print the digest of the sources this binary was built from and exit")
	)
	flag.Parse()

	if *showDigest {
		fmt.Println(sourceDigest)
		return
	}

	token := *tokenFlag
	if token == "" {
		token = os.Getenv(controlTokenEnv)
	}

	if (*controlSocket == "" && *controlURL == "") || (*controlSocket != "" && *controlURL != "") {
		fmt.Fprintln(os.Stderr, "drove-proxy: specify exactly one of --control-socket or --control-url")
		os.Exit(2)
	}

	var ctrl *proxy.ControlClient
	if *controlSocket != "" {
		ctrl = proxy.NewUnixControlClient(*controlSocket, token)
	} else {
		ctrl = proxy.NewHTTPControlClient(*controlURL, token)
	}

	handler := proxy.NewHandler(proxy.Options{
		Control: ctrl,
	})
	defer handler.CloseIdleConnections()

	ln, err := net.Listen("tcp", *listen)
	if err != nil {
		fmt.Fprintf(os.Stderr, "drove-proxy: listen %s: %v\n", *listen, err)
		os.Exit(1)
	}

	if *readyFD >= 0 {
		f := os.NewFile(uintptr(*readyFD), "ready")
		if f != nil {
			_, _ = fmt.Fprintf(f, "%s\n", ln.Addr().String())
			_ = f.Close()
		}
	}

	srv := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 30 * time.Second,
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	errCh := make(chan error, 1)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
			return
		}
		errCh <- nil
	}()

	select {
	case err := <-errCh:
		if err != nil {
			fmt.Fprintf(os.Stderr, "drove-proxy: serve error: %v\n", err)
			os.Exit(1)
		}
	case <-sigCh:
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		if err := <-errCh; err != nil {
			fmt.Fprintf(os.Stderr, "drove-proxy: shutdown error: %v\n", err)
			os.Exit(1)
		}
	}
}
