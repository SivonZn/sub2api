package service

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"

	pluginv1 "github.com/Wei-Shaw/sub2api/pkg/pluginapi/v1"
	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/tidwall/gjson"
)

func pluginMessageFailure(code, message string) *pluginv1.SendAccountMessageResponse {
	return &pluginv1.SendAccountMessageResponse{ErrorCode: code, ErrorMessage: message}
}

// SendPluginAccountMessage sends one turn on the selected account. Keep the RPC
// context through the response read, without gateway retries or failover.
func (s *OpenAIGatewayService) SendPluginAccountMessage(ctx context.Context, scope PluginAccountScope, req *pluginv1.SendAccountMessageRequest) *pluginv1.SendAccountMessageResponse {
	model := strings.TrimSpace(req.Model)
	account, err := s.accountRepo.GetByID(ctx, req.AccountId)
	if err != nil || account == nil || !account.IsOpenAIOAuth() || account.IsShadow() ||
		!scope.Contains(account.Platform, account.Type) {
		return pluginMessageFailure("account_unavailable", "账号不可用")
	}
	if !isOpenAICompatibleAccountEligibleForRequest(ctx, account, PlatformOpenAI, model, false, OpenAIEndpointCapabilityResponses) {
		return pluginMessageFailure("account_ineligible", "账号暂不可调度或不支持所选模型")
	}
	slot, err := s.tryAcquireAccountSlot(ctx, account.ID, account.Concurrency)
	if err != nil || !slot.Acquired {
		return pluginMessageFailure("account_busy", "账号并发槽不可用")
	}
	defer slot.ReleaseFunc()

	token, _, err := s.GetAccessToken(ctx, account)
	if err != nil {
		return pluginMessageFailure("auth_failed", "获取账号凭证失败")
	}
	upstreamModel := resolveOpenAIAccountUpstreamModelForRequest(account, model, false)
	upstream, err := s.buildPluginMessageRequest(ctx, account, req, upstreamModel, token)
	if err != nil {
		return pluginMessageFailure("request_failed", "构建请求失败")
	}
	resp, err := s.doOpenAIUpstream(upstream, resolveAccountProxyURL(account), account)
	if err != nil {
		return pluginMessageFailure("transport_failed", "连接上游失败")
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return pluginMessageFailure("upstream_error", "上游请求失败: "+http.StatusText(resp.StatusCode))
	}
	body, err := readUpstreamResponseBodyLimited(resp.Body, resolveUpstreamResponseReadLimit(s.cfg))
	if err != nil {
		return pluginMessageFailure("read_failed", "读取上游响应失败")
	}
	return parsePluginMessageSSE(string(body), upstreamModel)
}

func (s *OpenAIGatewayService) buildPluginMessageRequest(ctx context.Context, account *Account, req *pluginv1.SendAccountMessageRequest, model, token string) (*http.Request, error) {
	session := strings.TrimSpace(req.SessionKey)
	if session == "" {
		session = uuid.NewString()
	}
	instructions := req.Instructions
	if strings.TrimSpace(instructions) == "" {
		instructions = "Follow the user's instructions precisely. Answer without tools."
	}
	body := map[string]any{
		"model": model, "stream": true, "store": false, "instructions": instructions,
		"input": []any{map[string]any{
			"role": "user", "content": []any{map[string]string{"type": "input_text", "text": req.Prompt}},
		}},
	}
	if effort := strings.TrimSpace(req.ReasoningEffort); effort != "" {
		body["reasoning"] = map[string]string{"effort": effort}
	}

	// Use a per-turn context for the staged identity, never the admin UI request.
	inbound, err := http.NewRequestWithContext(ctx, http.MethodPost, "/v1/responses", nil)
	if err != nil {
		return nil, err
	}
	inbound.Header.Set("session_id", session)
	c := &gin.Context{Request: inbound}
	applyCodexAccountIdentityClientMetadataMap(body, codexAccountIdentitySource(c, account), getAPIKeyIDFromContext(c), session)
	ids := resolveCodexFingerprintIDsFromRequest(account, inbound.Header)
	applyCodexFingerprintClientMetadata(body, ids)
	stageCodexFingerprintIDs(c, ids)
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	return s.buildUpstreamRequest(ctx, c, account, payload, token, true, session, true)
}

func parsePluginMessageSSE(body, model string) *pluginv1.SendAccountMessageResponse {
	terminal, _, ok := extractOpenAISSETerminalEvent(body)
	if terminal == "response.failed" || terminal == "error" {
		return pluginMessageFailure("upstream_error", "上游生成失败")
	}
	if !ok || (terminal != "response.completed" && terminal != "response.done") {
		return pluginMessageFailure("incomplete_response", "上游响应未完成")
	}
	final, ok := extractCodexFinalResponse(body)
	if state := gjson.GetBytes(final, "status").String(); !ok || (state != "" && state != "completed") {
		return pluginMessageFailure("incomplete_response", "上游响应未完成")
	}
	text := extractOpenAIResponsesText(final)
	if text == "" {
		if output, found := reconstructResponseOutputFromSSE(body); found {
			text = extractOpenAIResponsesText([]byte(`{"output":` + string(output) + "}"))
		}
	}
	if strings.TrimSpace(text) == "" {
		return pluginMessageFailure("empty_response", "上游未返回文本")
	}
	if actual := gjson.GetBytes(final, "model").String(); actual != "" {
		model = actual
	}
	return &pluginv1.SendAccountMessageResponse{Success: true, Text: text, Model: model}
}
