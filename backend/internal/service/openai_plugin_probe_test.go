//go:build unit

package service

import (
	"context"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/Wei-Shaw/sub2api/internal/pkg/tlsfingerprint"
	pluginv1 "github.com/Wei-Shaw/sub2api/pkg/pluginapi/v1"
	hcplugin "github.com/hashicorp/go-plugin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"
)

const probeCompleted = "data: " + `{"type":"response.completed","response":{"model":"actual","output":[{"type":"message","content":[{"type":"output_text","text":"21"}]}]}}` + "\n\n"

type probeHTTP func(*http.Request, string, int64, *tlsfingerprint.Profile) (*http.Response, error)

func (f probeHTTP) Do(r *http.Request, p string, id int64, _ int) (*http.Response, error) {
	return f(r, p, id, nil)
}
func (f probeHTTP) DoWithTLS(r *http.Request, p string, id int64, _ int, profile *tlsfingerprint.Profile) (*http.Response, error) {
	return f(r, p, id, profile)
}

// Match the repository's fresh account per lookup, including mutable model caches.
type probeRepo struct {
	AccountRepository
	account *Account
}

func (r probeRepo) GetByID(_ context.Context, id int64) (*Account, error) {
	if id != r.account.ID {
		return nil, ErrAccountNotFound
	}
	a := *r.account
	return &a, nil
}

func probeServer() (*pluginHostServiceServer, *OpenAIGatewayService, *Account) {
	account := &Account{ID: 7, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Status: StatusActive, Schedulable: true, Concurrency: 3, Credentials: map[string]any{"access_token": "fixture"}}
	s := &OpenAIGatewayService{accountRepo: probeRepo{account: account}}
	scope := newPluginAccountScope(pluginAccountScopeEntry{Platform: PlatformOpenAI, AccountType: AccountTypeOAuth})
	return newPluginHostServiceServer("test", nil, s, scope), s, account
}

func probeInput() *pluginv1.SendAccountMessageRequest {
	return &pluginv1.SendAccountMessageRequest{AccountId: 7, Model: "gpt-5", Prompt: "question"}
}

func TestPluginMessageNative(t *testing.T) {
	host, s, a := probeServer()
	id := int64(4)
	a.ProxyID = &id
	a.Proxy = &Proxy{Protocol: "http", Host: "localhost", Port: 8000}
	req := probeInput()
	req.SessionKey = "logical"
	req.RequestId = "req"
	req.Instructions = "verbatim"
	req.ReasoningEffort = "low"
	req.TimeoutSeconds = 1
	var sessions []string
	s.httpUpstream = probeHTTP(func(r *http.Request, p string, id int64, profile *tlsfingerprint.Profile) (*http.Response, error) {
		require.Equal(t, a.ID, id)
		require.Equal(t, a.Proxy.URL(), p)
		require.Nil(t, profile) // Native OpenAI forwarding uses HTTPUpstream.Do.
		require.Equal(t, chatgptCodexURL, r.URL.String())
		require.Equal(t, "Bearer fixture", r.Header.Get("Authorization"))
		deadline, ok := r.Context().Deadline()
		require.True(t, ok && time.Until(deadline) <= time.Second)
		raw, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		if r.Header.Get("Content-Encoding") == "zstd" {
			raw = decodeZstd(t, raw)
		}
		body := gjson.ParseBytes(raw)
		require.Equal(t, "question", body.Get("input.0.content.0.text").String())
		require.Equal(t, "verbatim", body.Get("instructions").String())
		require.Equal(t, "low", body.Get("reasoning.effort").String())
		require.True(t, body.Get("stream").Bool())
		require.Equal(t, "false", body.Get("store").Raw)
		for _, field := range []string{"tools", "previous_response_id", "max_output_tokens"} {
			require.False(t, body.Get(field).Exists())
		}
		session := r.Header.Get("session_id")
		require.NotEmpty(t, session)
		require.NotEqual(t, req.SessionKey, session)
		sessions = append(sessions, session)
		if len(sessions) == 3 {
			require.Equal(t, session, body.Get("client_metadata.session_id").String())
			require.NotEmpty(t, r.Header.Get("x-codex-installation-id"))
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(probeCompleted))}, nil
	})
	for i := range 3 {
		if i == 2 {
			a.Extra = prepareCodexFingerprintExtraForCreate(a.Platform, a.Type, map[string]any{codexFingerprintModeExtraKey: "session"})
		}
		out, err := host.SendAccountMessage(t.Context(), req)
		require.NoError(t, err)
		require.True(t, out.Success, out.String())
		require.Equal(t, "21", out.Text)
		require.Equal(t, "actual", out.Model)
		require.Equal(t, "req", out.RequestId)
	}
	require.Equal(t, sessions[0], sessions[1])
}

func TestPluginMessageGuards(t *testing.T) {
	host, s, a := probeServer()
	req := probeInput()
	for _, bad := range []*pluginv1.SendAccountMessageRequest{nil, {}, {AccountId: 7, Model: "m", Prompt: " "}, {AccountId: 7, Model: "m", Prompt: "p", TimeoutSeconds: -1}} {
		_, err := host.SendAccountMessage(t.Context(), bad)
		require.Equal(t, codes.InvalidArgument, status.Code(err))
	}
	cache := &stubConcurrencyCacheForTest{}
	s.concurrencyService = NewConcurrencyService(cache)
	check := func(code string) {
		out, err := host.SendAccountMessage(t.Context(), req)
		require.NoError(t, err)
		require.False(t, out.Success)
		require.NotEmpty(t, out.RequestId)
		require.Equal(t, code, out.ErrorCode)
	}
	check("account_busy")
	a.Schedulable = false
	check("account_ineligible")
	a.Schedulable = true
	a.Credentials["model_mapping"] = map[string]any{"only-this": "gpt-5"}
	check("account_ineligible")
	a.ParentAccountID = &a.ID
	check("account_unavailable")
	req.AccountId = 100
	check("account_unavailable")
	require.Empty(t, cache.releasedAccountIDs)
	host.directory = &fakeAccountDirectory{}
	_, err := host.SendAccountMessage(t.Context(), req)
	require.Equal(t, codes.Unimplemented, status.Code(err))
}

func TestPluginMessageCancellation(t *testing.T) {
	host, s, _ := probeServer()
	cache := &stubConcurrencyCacheForTest{acquireResult: true}
	s.concurrencyService = NewConcurrencyService(cache)
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	req := probeInput()
	req.TimeoutSeconds = 10
	s.httpUpstream = probeHTTP(func(r *http.Request, _ string, _ int64, _ *tlsfingerprint.Profile) (*http.Response, error) {
		want, _ := ctx.Deadline()
		got, _ := r.Context().Deadline()
		require.Equal(t, want, got)
		cancel()
		return nil, r.Context().Err()
	})
	_, err := host.SendAccountMessage(ctx, req)
	require.Equal(t, codes.Canceled, status.Code(err))
	require.Equal(t, []int64{7}, cache.releasedAccountIDs)
	expired, stop := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
	defer stop()
	_, err = host.SendAccountMessage(expired, req)
	require.Equal(t, codes.DeadlineExceeded, status.Code(err))
}

func TestPluginMessageSSE(t *testing.T) {
	delta := "data: " + `{"type":"response.output_text.delta","delta":"answer","output_index":0,"content_index":0}` + "\n\n"
	done := "data: " + `{"type":"response.done","response":{"output":[]}}` + "\n\n"
	out := parsePluginMessageSSE(delta+done, "fallback")
	require.True(t, out.Success, out.String())
	require.Equal(t, "answer", out.Text)
	require.Equal(t, "fallback", out.Model)
	for body, code := range map[string]string{
		delta: "incomplete_response", done: "empty_response",
		delta + `data: {"type":"response.incomplete"}`:                                   "incomplete_response",
		delta + `data: {"type":"response.failed","error":{"message":"secret"}}`:          "upstream_error",
		delta + `data: {"type":"response.completed","response":{"status":"incomplete"}}`: "incomplete_response",
	} {
		result := parsePluginMessageSSE(body, "fallback")
		require.Equal(t, code, result.ErrorCode)
		require.NotContains(t, result.String(), "secret")
		require.Empty(t, result.Text)
	}
}

type probeTransport struct {
	pluginv1.UnimplementedTransportPluginServer
	starts chan *pluginv1.ForwardRequestStart
	resume chan struct{}
}

func (p *probeTransport) Forward(stream pluginv1.TransportPlugin_ForwardServer) error {
	first, err := stream.Recv()
	if err != nil {
		return err
	}
	p.starts <- first.GetStart()
	for {
		frame, err := stream.Recv()
		if err != nil {
			return err
		}
		if frame.GetBodyEnd() {
			break
		}
	}
	select {
	case <-p.resume:
	case <-stream.Context().Done():
		return stream.Context().Err()
	}
	if err := stream.Send(&pluginv1.ForwardResponse{Frame: &pluginv1.ForwardResponse_Start{Start: &pluginv1.ForwardResponseStart{StatusCode: 200}}}); err != nil {
		return err
	}
	return stream.Send(&pluginv1.ForwardResponse{Frame: &pluginv1.ForwardResponse_BodyChunk{BodyChunk: []byte(probeCompleted)}})
}

func TestPluginMessageConcurrentTransport(t *testing.T) {
	host, s, _ := probeServer()
	transport := &probeTransport{starts: make(chan *pluginv1.ForwardRequestStart, 3), resume: make(chan struct{})}
	listener := bufconn.Listen(1 << 20)
	server := grpc.NewServer()
	pluginv1.RegisterHostServiceServer(server, host)
	pluginv1.RegisterTransportPluginServer(server, transport)
	go func() { _ = server.Serve(listener) }()
	defer server.Stop()
	conn, err := grpc.NewClient("passthrough:///probe", grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return listener.DialContext(ctx) }))
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()
	rt := &pluginRuntime{client: &hcplugin.Client{}, api: pluginv1.NewTransportPluginClient(conn)}
	s.pluginManager = &PluginManager{}
	s.pluginManager.route.Store(&pluginRoute{runtime: rt, rolloutPercent: 100})
	client := pluginv1.NewHostServiceClient(conn)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	type result struct {
		out *pluginv1.SendAccountMessageResponse
		err error
	}
	results := make(chan result, 3)
	for range 3 {
		go func() {
			req := probeInput()
			req.TaskId = "batch"
			out, err := client.SendAccountMessage(ctx, req)
			results <- result{out, err}
		}()
	}
	sessions := map[string]bool{}
	for range 3 {
		select {
		case start := <-transport.starts:
			require.Equal(t, int64(7), start.AccountId)
			session := headersFromPlugin(start.Headers).Get("session_id")
			require.NotEmpty(t, session)
			sessions[session] = true
		case r := <-results:
			t.Fatalf("unexpected early result: %v %v", r.out, r.err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
	}
	require.Len(t, sessions, 3)
	close(transport.resume)
	ids := map[string]bool{}
	for range 3 {
		r := <-results
		require.NoError(t, r.err)
		require.True(t, r.out.Success, r.out.String())
		require.Equal(t, "21", r.out.Text)
		require.NotEmpty(t, r.out.RequestId)
		ids[r.out.RequestId] = true
	}
	require.Len(t, ids, 3)
	require.Zero(t, rt.inFlight.Load())
}

func TestPluginMessageFailureReleasesSlot(t *testing.T) {
	host, s, _ := probeServer()
	cache := &stubConcurrencyCacheForTest{acquireResult: true}
	s.concurrencyService = NewConcurrencyService(cache)
	s.cfg = &config.Config{}
	s.cfg.Gateway.UpstreamResponseReadMaxBytes = 4
	for httpCode, code := range map[int]string{429: "upstream_error", 200: "read_failed"} {
		calls := 0
		s.httpUpstream = probeHTTP(func(_ *http.Request, _ string, id int64, _ *tlsfingerprint.Profile) (*http.Response, error) {
			calls++
			require.Equal(t, int64(7), id)
			return &http.Response{StatusCode: httpCode, Body: io.NopCloser(strings.NewReader("secret"))}, nil
		})
		out, err := host.SendAccountMessage(t.Context(), probeInput())
		require.NoError(t, err)
		require.Equal(t, code, out.ErrorCode)
		require.NotContains(t, out.String(), "secret")
		require.Equal(t, 1, calls)
	}
	require.Equal(t, []int64{7, 7}, cache.releasedAccountIDs)
}
