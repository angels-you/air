package openai

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"

	"github.com/angels-you/air/internal/providers"
	"github.com/angels-you/air/internal/schema"
	"github.com/angels-you/air/models"
)

// structured sends schema-constrained requests to the Responses API.
type structured struct {
	cfg    Config
	model  string
	client *providers.Client
	prompt *Prompt
	schema *schema.Schema
}

// responseRequest is POST /v1/responses.
type responseRequest struct {
	Model           string         `json:"model"`
	Instructions    string         `json:"instructions"`
	Input           []inputMessage `json:"input"`
	Text            textConfig     `json:"text"`
	MaxOutputTokens int            `json:"max_output_tokens"`
	Store           bool           `json:"store"`
}

// inputMessage is one input item.
type inputMessage struct {
	Role    string         `json:"role"`
	Content []inputContent `json:"content"`
}

// inputContent is one content part.
type inputContent struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

// textConfig asks for Structured Outputs.
type textConfig struct {
	Format formatConfig `json:"format"`
}

// formatConfig is the json schema format.
type formatConfig struct {
	Type   string         `json:"type"`
	Name   string         `json:"name"`
	Schema map[string]any `json:"schema"`
	Strict bool           `json:"strict"`
}

// response is the answer of /v1/responses.
type response struct {
	ID                string `json:"id"`
	Model             string `json:"model"`
	Status            string `json:"status"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
	Output []struct {
		Type    string `json:"type"`
		Content []struct {
			Type    string `json:"type"`
			Text    string `json:"text"`
			Refusal string `json:"refusal"`
		} `json:"content"`
	} `json:"output"`
	Usage *struct {
		InputTokens        int64 `json:"input_tokens"`
		OutputTokens       int64 `json:"output_tokens"`
		InputTokensDetails struct {
			CachedTokens int64 `json:"cached_tokens"`
		} `json:"input_tokens_details"`
	} `json:"usage"`
}

// request sends one user input and decodes a validated answer into dst.
func (a *structured) request(ctx context.Context, provider providers.Provider, name, instructions, input string, limit int, dst any) (*models.ProviderResult, error) {
	return a.requestContent(ctx, provider, name, instructions, []inputContent{{Type: "input_text", Text: input}}, limit, dst)
}

// requestContent sends text and optional image parts in one Responses request.
func (a *structured) requestContent(ctx context.Context, provider providers.Provider, name, instructions string, content []inputContent, limit int, dst any) (*models.ProviderResult, error) {
	body := responseRequest{
		Model:        a.model,
		Instructions: instructions,
		Input: []inputMessage{{
			Role:    "user",
			Content: content,
		}},
		Text: textConfig{Format: formatConfig{
			Type:   "json_schema",
			Name:   name,
			Schema: a.schema.Raw(),
			Strict: true,
		}},
		MaxOutputTokens: limit,
		Store:           false,
	}

	call := providers.Call{
		Build:    providers.JSONRequest(http.MethodPost, a.cfg.endpoint("/responses"), body, a.cfg.headers()),
		Classify: classify,
	}

	resp, perr := a.client.Do(ctx, call)
	if perr != nil {
		return nil, perr
	}

	return a.parse(resp, provider, dst)
}

// parse keeps usage even when the model refuses or returns invalid output.
func (a *structured) parse(resp *providers.Response, provider providers.Provider, dst any) (*models.ProviderResult, error) {
	var out response
	if perr := providers.Decode(resp.Body, &out); perr != nil {
		return nil, perr
	}

	r := providers.NewResult(provider, models.StatusComplete)
	r.Attempts = resp.Attempts
	r.Model = out.Model
	if r.Model == "" {
		r.Model = a.model
	}
	r.Version = r.Model

	if out.Usage != nil {
		r.Usage = &models.Usage{
			InputTokens:  out.Usage.InputTokens,
			OutputTokens: out.Usage.OutputTokens,
			CachedTokens: out.Usage.InputTokensDetails.CachedTokens,
			Requests:     1,
		}
	}

	r.Data = map[string]any{"response_id": out.ID, "prompt_version": a.prompt.Version, "prompt_sha256": a.prompt.SHA256}
	if out.Error != nil {
		return a.failed(r, models.CodeProviderError, "response error: "+providers.Cut(out.Error.Message, 300))
	}

	var text, refusal string
	for _, item := range out.Output {
		if item.Type != "message" {
			continue
		}

		for _, c := range item.Content {
			switch c.Type {
			case "output_text":
				text += c.Text
			case "refusal":
				refusal += c.Refusal
			}
		}
	}

	switch {
	case refusal != "":
		return a.failed(r, models.CodeRefusal, "the model refused: "+providers.Cut(refusal, 300))
	case out.Status == "incomplete":
		reason := ""
		if out.IncompleteDetails != nil {
			reason = out.IncompleteDetails.Reason
		}
		return a.failed(r, models.CodeIncomplete, "the response is incomplete: "+reason)
	case out.Status != "" && out.Status != "completed":
		return a.failed(r, models.CodeProviderError, "response status "+out.Status)
	case strings.TrimSpace(text) == "":
		return a.failed(r, models.CodeBadResponse, "the response has no text")
	}

	err := a.schema.ValidateJSON([]byte(text))
	if err != nil {
		return a.failed(r, models.CodeSchemaViolation, "the response does not match the schema: "+providers.Cut(err.Error(), 500))
	}

	err = json.Unmarshal([]byte(text), dst)
	if err != nil {
		return a.failed(r, models.CodeSchemaViolation, "the response does not decode: "+err.Error())
	}

	return r, nil
}

// failed preserves the response metadata and records the failure.
func (a *structured) failed(r *models.ProviderResult, code, message string) (*models.ProviderResult, error) {
	r.Status = models.StatusFailed
	r.Error = models.NewError(code, message, false, nil)
	return r, nil
}
