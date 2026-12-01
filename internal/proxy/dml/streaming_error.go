package dml

import (
	"github.com/cockroachdb/errors"

	"github.com/milvus-io/milvus/internal/distributed/streaming"
	"github.com/milvus-io/milvus/internal/util/streamingutil/status"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// unwrapStreamingMutationError projects missing transaction history to a public
// error. An unknown outcome on any shard must take precedence over a rejection
// on another shard, especially a CAS rejection that could trigger replay.
// Responses must be in the original message order, as guaranteed by AppendMessages.
func unwrapStreamingMutationError(resp streaming.AppendResponses, msgs []message.MutableMessage) error {
	var firstErr, casErr error
	for i, response := range resp.Responses {
		if response.Error == nil {
			continue
		}
		err := projectStreamingMutationError(response.Error, msgs[i].VChannel())
		if errors.Is(err, merr.ErrServiceWriteOutcomeUnknown) {
			return err
		}
		if isPartialUpdateCASRetry(err) {
			if casErr == nil {
				casErr = err
			}
		} else if firstErr == nil {
			firstErr = err
		}
	}
	if firstErr != nil {
		return firstErr
	}
	return casErr
}

// projectStreamingMutationError is shared by whole-append projection and
// per-message settlement, so rerouting preserves the same public error code.
func projectStreamingMutationError(err error, vchannel string) error {
	if status.AsStreamingError(err).IsTxnNotFound() {
		return merr.Wrapf(merr.ErrServiceWriteOutcomeUnknown, "vchannel=%s", vchannel)
	}
	return err
}
