package queryclient

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/views/queryclient/resolver"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/internal/views/viewerror"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Exercise Phase 2 -> whole-request retry with adaptive settings enabled. A
// canceled old worker may still return data; no shard may mix that attempt's
// results or admitted plan with the replacement publication at the fixed B.
func TestLineageAdaptiveWholeRequestRetry(t *testing.T) {
	shards := barrierTestShards("lineage")
	indices := map[string]int64{lineageS: 1, lineageT1: 2, lineageT2: 3, plainA: 4}
	planner := newBarrierTestPlanner()
	var mu sync.Mutex
	identities := make(map[uint64]map[string]resolver.Shard)
	var oldWorkerFinished, prematureRetry, prematureExecution atomic.Bool
	planner.afterPlan = func(ctx context.Context, shard qviews.ShardID, response *viewpb.GetQueryPlanResponse) error {
		identity := ctx.Value(servingShardContextKey{}).(resolver.Shard)
		if identity.ShardSetEpoch == 3 && !oldWorkerFinished.Load() {
			prematureRetry.Store(true)
		}
		mu.Lock()
		if identities[identity.ShardSetEpoch] == nil {
			identities[identity.ShardSetEpoch] = make(map[string]resolver.Shard)
		}
		identities[identity.ShardSetEpoch][shard.VChannel] = identity
		mu.Unlock()
		response.Plan.Version.QueryVersion = int64(identity.ShardSetEpoch)
		return nil
	}
	oldWorkerStarted := make(chan struct{})
	oldWorkerCanceled, releaseOldWorker := make(chan struct{}), make(chan struct{})
	var startedOnce, canceledOnce, releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseOldWorker) }) }
	defer release()
	workers := &legacyServiceClient{queryOnView: func(ctx context.Context, _ qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
		epoch := uint64(req.GetVersion().GetQueryVersion())
		mu.Lock()
		if len(identities[epoch]) != len(shards) {
			prematureExecution.Store(true)
		}
		mu.Unlock()
		channel := req.GetShardId().GetVchannel()
		if epoch == 2 {
			switch channel {
			case lineageT1:
				select {
				case <-oldWorkerStarted:
					return nil, viewerror.NewGRPCStatusFromViewError(viewerror.NewViewInvalidated("admitted generation retired")).Err()
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			case plainA:
				startedOnce.Do(func() { close(oldWorkerStarted) })
				<-ctx.Done()
				canceledOnce.Do(func() { close(oldWorkerCanceled) })
				<-releaseOldWorker
				// Model a success already in flight when the sibling cancels us.
				defer oldWorkerFinished.Store(true)
			}
		}
		return &viewpb.QueryOnViewResponse{LegacyResults: newTestQueryChunk([]int64{int64(epoch)*100 + indices[channel]})}, nil
	}}
	client := newBarrierTestClient(t, planner, workers, shards, barrierTestPolicy("both"))
	meta := &admissionMetadata{split: true, owners: []string{lineageT1, lineageT2, plainA}}
	var publications atomic.Uint64
	client.shardResolver = withServingResolver(resolver.NewShardResolverImpl(meta), &servingCacheClient{get: func(context.Context, int64) (*querypb.GetQueryViewLoadInfoResponse, error) {
		attempt := publications.Add(1)
		info := &querypb.GetQueryViewLoadInfoResponse{Status: merr.Success(), CollectionID: 100, Version: 10 + attempt, ReadSchemaVersion: 7, ShardSetEpoch: 1 + attempt}
		for _, shard := range shards {
			published := &viewpb.DataViewOfShard{Vchannel: shard.VChannel}
			if shard.Lineage != nil {
				published.Lineage = &viewpb.QueryViewLineage{Vchannels: shard.Lineage.VChannels, SwitchTimetick: shard.Lineage.SwitchTimeTick}
			}
			info.ServingShards = append(info.ServingShards, published)
		}
		return info, nil
	}})
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	var result *LegacyQueryResult
	done := make(chan error, 1)
	go func() {
		var err error
		result, err = client.Query(ctx, &LegacyQueryRequest{
			Req: &internalpb.RetrieveRequest{CollectionID: 100, SchemaVersion: 7, Limit: 10}, BarrierMVCC: 150, AllowStreaming: true,
		})
		done <- err
	}()
	select {
	case <-oldWorkerCanceled:
	case <-ctx.Done():
		t.Fatal("old worker was not canceled after the admitted sibling failed")
	}
	// Keep the canceled RPC alive: retry cannot refresh or start another plan
	// until the old attempt has joined, even though its failure is already known.
	require.Never(t, func() bool { return publications.Load() > 1 || prematureRetry.Load() }, 30*time.Millisecond, time.Millisecond)
	release()
	select {
	case err := <-done:
		require.NoError(t, err)
	case <-ctx.Done():
		t.Fatal("whole-request retry did not finish after the old worker exited")
	}
	require.Nil(t, result.Stream, "adaptive settings keep the legacy entry on batch")
	require.True(t, oldWorkerFinished.Load())
	require.False(t, prematureRetry.Load(), "old workers must exit before any replacement plan")
	require.False(t, prematureExecution.Load(), "every generation must pass its own planning barrier")
	require.EqualValues(t, 2, publications.Load(), "the rejected publication must be refreshed once")
	require.Equal(t, 1, meta.refreshes)
	require.Len(t, result.Plans, 4)
	require.Len(t, result.Results, 4)
	for i, shard := range shards {
		requests := planner.planRequests(shard.VChannel)
		require.Len(t, requests, 2, "one plan per shard in each complete request attempt")
		for attempt, request := range requests {
			require.EqualValues(t, attempt+2, request.GetShardSetEpoch())
			require.EqualValues(t, attempt+11, request.GetLoadInfoVersion())
			require.EqualValues(t, 7, request.GetReadSchemaVersion())
			if shard.VChannel == lineageS {
				require.True(t, proto.Equal(sourceMVCC(150, 150, 150), request.GetQueryPlanMvcc()))
			} else {
				require.EqualValues(t, 150, request.GetBarrierMvcc())
			}
		}
		require.EqualValues(t, 3, result.Plans[i].Version.GetQueryVersion())
		require.Equal(t, []int64{300 + indices[shard.VChannel]}, result.Results[i].GetIds().GetIntId().GetData(), "old successful and late responses must both be discarded")
		require.EqualValues(t, 150, result.Results[i].GetMvccTimestamp())
	}
}
