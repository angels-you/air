// Package natstest starts a real nats-server with JetStream for tests;
// a test is skipped when the binary is not in PATH (or NATS_SERVER_BIN).
package natstest

import (
	"bytes"
	"net"
	"os"
	"os/exec"
	"strconv"
	"testing"
	"time"

	"github.com/nats-io/nats.go"
)

// Server is the url of a fresh JetStream server, stopped after the test.
func Server(t testing.TB, args ...string) string {
	t.Helper()

	url, _ := Restartable(t, args...)
	return url
}

// Restartable is a server whose restart function stops it and starts it
// again on the same port and store (reconnect tests).
func Restartable(t testing.TB, args ...string) (url string, restart func(down time.Duration)) {
	t.Helper()

	bin := os.Getenv("NATS_SERVER_BIN")
	if bin == "" {
		var err error
		bin, err = exec.LookPath("nats-server")
		if err != nil {
			t.Skip("nats-server is not in PATH")
		}
	}

	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := strconv.Itoa(lis.Addr().(*net.TCPAddr).Port)
	lis.Close()

	dir := t.TempDir()
	url = "nats://127.0.0.1:" + port

	var cmd *exec.Cmd
	var out bytes.Buffer
	start := func() {
		cmd = exec.Command(bin, append([]string{"-js", "-a", "127.0.0.1", "-p", port, "-sd", dir}, args...)...)
		cmd.Stdout = &out
		cmd.Stderr = &out
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		wait(t, url, &out)
	}
	stop := func() {
		cmd.Process.Kill()
		cmd.Wait()
	}

	start()
	t.Cleanup(stop)

	return url, func(down time.Duration) {
		stop()
		time.Sleep(down)
		start()
	}
}

// wait blocks until the server answers.
func wait(t testing.TB, url string, out *bytes.Buffer) {
	t.Helper()
	for range 100 {
		nc, err := nats.Connect(url)
		if err == nil {
			nc.Close()
			return
		}
		time.Sleep(50 * time.Millisecond)
	}

	t.Fatalf("nats-server did not start: %s", out.String())
}
