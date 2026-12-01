package queryclient

import (
	"context"
	"fmt"
	"math/rand"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/snview"
	"github.com/milvus-io/milvus/internal/views/queryclient/resolver"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/internal/views/viewerror"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Unlike the older single-replica fixture, plans retain the requested replica.
// Hooks run at the remote planning boundary, before the client admits a plan.
type barrierTestPlanner struct {
	*lineageTestSN
	twoStage  bool
	afterPlan func(context.Context, qviews.ShardID, *viewpb.GetQueryPlanResponse) error
}

func (p *barrierTestPlanner) GetQueryPlan(ctx context.Context, shard qviews.ShardID, req *viewpb.GetQueryPlanRequest) (*viewpb.GetQueryPlanResponse, error) {
	response, err := p.lineageTestSN.GetQueryPlan(ctx, shard, req)
	if err != nil {
		return nil, err
	}
	response.Plan.ShardId = shard.IntoProto()
	if p.twoStage {
		prepared := twoStageResponse(shard)
		prepared.Plan.Mvcc = response.Plan.Mvcc
		prepared.Plan.GetLegacySearchRequest().SchemaVersion = req.GetLegacySearchRequest().GetSchemaVersion()
		response = prepared
	}
	if p.afterPlan != nil {
		if err := p.afterPlan(ctx, shard, response); err != nil {
			return nil, err
		}
	}
	return response, nil
}

func newBarrierTestPlanner() *barrierTestPlanner {
	p := &barrierTestPlanner{lineageTestSN: newLineageTestSN()}
	p.setPrefix(lineageT1, 120, 110)
	p.setPrefix(lineageT2, 100, 110)
	return p
}

func barrierTestPolicy(name string) ReplicaSelectionConfig {
	cfg := adaptiveTestConfig()
	cfg.LatencyWeighted = name == "weighted" || name == "both"
	cfg.HedgeEnabled = name == "hedge" || name == "both"
	return cfg
}

func newBarrierTestClient(t *testing.T, planner QueryPlanClient, workers ViewQueryServiceClient, shards []resolver.Shard, cfg ReplicaSelectionConfig) *legacyClient {
	t.Helper()
	client := newLegacyClient(ViewQueryClientConfig{MaxRetries: 2, ReplicaSelection: func() ReplicaSelectionConfig { return cfg }}, planner, workers, &lineageTestResolver{shards: shards})
	client.shardClient.selection.rng = rand.New(rand.NewSource(2))
	client.shardClient.replicas.Close()
	directory := snview.NewReplicaDirectoryForTest()
	streams := make(map[string]wal.ReplicaWatchStream)
	for _, shard := range shards {
		physical := funcutil.ToPhysicalChannel(shard.VChannel)
		if _, exists := streams[physical]; !exists {
			streams[physical] = directory.AcquireStream(t.Context(), physical, nil)
		}
	}
	patch := mockey.Mock((*replicaTestSource).SubscribeReplicas).To(func(_ *replicaTestSource, channel string, handler wal.ReplicaWatchHandler) (wal.ReplicaWatchSubscription, error) {
		return streams[funcutil.ToPhysicalChannel(channel)].Subscribe(t.Context(), channel, handler)
	}).Build()
	router := newReplicaRouter(&replicaTestSource{})
	t.Cleanup(func() {
		router.Close()
		for _, stream := range streams {
			stream.Close()
		}
		directory.Close()
		patch.UnPatch()
	})
	client.shardClient.replicas = router
	for _, shard := range shards {
		version := qviews.QueryViewVersion{QueryVersion: 1}
		directory.Set(shard.VChannel, 1, &version, false)
		directory.Set(shard.VChannel, 2, &version, false)
		route, err := router.route(shard.VChannel)
		require.NoError(t, err)
		require.Eventually(t, func() bool {
			route.mu.Lock()
			defer route.mu.Unlock()
			return route.snapshot.Valid && len(route.snapshot.Replicas) == 2
		}, time.Second, time.Millisecond)
	}
	return client
}

func barrierTestShards(topology string) []resolver.Shard {
	shards := append(lineageShards(), resolver.Shard{VChannel: plainA})
	if topology != "lineage" {
		for i := range shards {
			shards[i].Lineage = nil
			if topology == "epoch" {
				shards[i].ShardSetEpoch = 3
			} else {
				shards[i].LoadInfoVersion = 10
			}
		}
	}
	return shards
}

// Both typed and legacy entry points must stop execution while any logical
// shard is still planning, even when its replica could otherwise be hedged.
func TestLineageAdaptiveConfigPreservesPlanningBarrier(t *testing.T) {
	for _, policy := range []string{"weighted", "hedge", "both"} {
		for _, topology := range []string{"lineage", "epoch", "load"} {
			for _, operation := range []string{"search", "query", "search_stream_allowed", "query_stream_allowed", "two_stage", "typed_search", "typed_query"} {
				t.Run(policy+"/"+topology+"/"+operation, func(t *testing.T) {
					testAdaptiveBlockedPlan(t, policy, topology, operation, lineageT2, false)
				})
			}
		}
		for _, operation := range []string{"search", "query"} {
			for _, cancel := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/source_last/%s/cancel=%t", policy, operation, cancel), func(t *testing.T) {
					testAdaptiveBlockedPlan(t, policy, "lineage", operation, lineageS, cancel)
				})
			}
		}
	}
}

func testAdaptiveBlockedPlan(t *testing.T, policy, topology, operation, blockedChannel string, cancelRequest bool) {
	t.Helper()
	planner := newBarrierTestPlanner()
	if operation == "two_stage" {
		enableTwoStageSearch(t)
		planner.twoStage = true
	}
	blocked, ready, release := make(chan struct{}), make(chan struct{}), make(chan struct{})
	var blockedOnce, readyOnce sync.Once
	planner.afterPlan = func(ctx context.Context, shard qviews.ShardID, _ *viewpb.GetQueryPlanResponse) error {
		if shard.VChannel == blockedChannel {
			blockedOnce.Do(func() { close(blocked) })
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-release:
				return merr.WrapErrServiceInternalMsg("injected shard planning failure")
			}
		}
		if shard.VChannel == lineageT1 {
			readyOnce.Do(func() { close(ready) })
		}
		return nil
	}
	var executions atomic.Int32
	unexpected := func() error {
		executions.Add(1)
		return merr.WrapErrServiceInternalMsg("execution escaped the planning barrier")
	}
	workers := &legacyServiceClient{
		searchOnView: func(context.Context, qviews.WorkNode, *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
			return nil, unexpected()
		},
		queryOnView: func(context.Context, qviews.WorkNode, *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
			return nil, unexpected()
		},
	}
	shards := barrierTestShards(topology)
	client := newBarrierTestClient(t, planner, workers, shards, barrierTestPolicy(policy))
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		search := &internalpb.SearchRequest{CollectionID: 100, Nq: 1, Topk: 1, MetricType: "IP"}
		query := &internalpb.RetrieveRequest{CollectionID: 100}
		var err error
		switch operation {
		case "typed_search":
			typed := &viewQueryClientImpl{shardClient: client.shardClient}
			_, err = typed.searchAllShards(ctx, shards, search, nil, 0, newLegacySearchCollector(), nil)
		case "typed_query":
			typed := &viewQueryClientImpl{shardClient: client.shardClient}
			_, err = typed.queryAllShards(ctx, shards, query, nil, 0, newLegacyQueryCollector(), nil)
		case "query", "query_stream_allowed":
			_, err = client.Query(ctx, &LegacyQueryRequest{Req: query, AllowStreaming: operation == "query_stream_allowed"})
		default:
			_, err = client.Search(ctx, &LegacySearchRequest{Req: search, AllowStreaming: operation == "search_stream_allowed"})
		}
		done <- err
	}()
	for _, signal := range []<-chan struct{}{blocked, ready} {
		select {
		case <-signal:
		case err := <-done:
			t.Fatalf("request ended before blocked and sibling plans arrived: %v; executions=%d", err, executions.Load())
		case <-ctx.Done():
			t.Fatal("planning did not reach the requested boundary")
		}
	}
	// Exceeds the fresh 1 ms hedge delay, allowing an incorrect dispatcher to
	// race the second replica while this logical shard still has no plan.
	require.Never(t, func() bool { return executions.Load() > 0 }, 30*time.Millisecond, time.Millisecond)
	if cancelRequest {
		cancel()
	} else {
		close(release)
	}
	select {
	case err := <-done:
		if cancelRequest {
			require.EqualValues(t, merr.CanceledCode, merr.Code(err))
		} else {
			require.ErrorContains(t, err, "injected shard planning failure")
		}
	case <-time.After(time.Second):
		t.Fatal("planning waiters did not exit after failure/cancellation")
	}
	require.Zero(t, executions.Load())
}

// A rejected Phase 1 plan may fail over. Only its accepted replacement may
// notify the lineage source and arrive at the real request barrier.
func TestBarrierShardPlanAdmissionCounts(t *testing.T) {
	for _, operation := range []string{"search", "query"} {
		for _, rejectFirst := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/phase1_overload=%t", operation, rejectFirst), func(t *testing.T) {
				planner := newBarrierTestPlanner()
				if rejectFirst {
					planner.planErrs[lineageT1] = []error{viewerror.NewGRPCStatusFromError(merr.WrapErrTooManyRequests(10)).Err()}
				}
				shards := barrierTestShards("lineage")
				var mu sync.Mutex
				arrivals, notifications := map[string]int{}, map[string]int{}
				var premature atomic.Int32
				check := func() {
					mu.Lock()
					defer mu.Unlock()
					for _, shard := range shards {
						if arrivals[shard.VChannel] != 1 {
							premature.Add(1)
						}
					}
				}
				workers := &legacyServiceClient{
					searchOnView: func(context.Context, qviews.WorkNode, *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
						check()
						return &viewpb.SearchOnViewResponse{LegacyResults: &internalpb.SearchResults{Status: merr.Success()}}, nil
					},
					queryOnView: func(context.Context, qviews.WorkNode, *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
						check()
						return &viewpb.QueryOnViewResponse{LegacyResults: &internalpb.RetrieveResults{Status: merr.Success()}}, nil
					},
				}
				client := newBarrierTestClient(t, planner, workers, shards, barrierTestPolicy("both"))
				ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
				defer cancel()
				err := client.shardClient.fanOutShards(ctx, shards, requestReadPoint{consistencyLevel: commonpb.ConsistencyLevel_Strong}, func(ctx context.Context, _ int, read shardReadPoint) error {
					await := func(ctx context.Context) error {
						mu.Lock()
						arrivals[read.vchannel]++
						mu.Unlock()
						return read.awaitPlans(ctx)
					}
					var observe func(*viewpb.QueryPlan)
					if read.onPlan != nil {
						observe = func(plan *viewpb.QueryPlan) {
							mu.Lock()
							notifications[read.vchannel]++
							mu.Unlock()
							read.onPlan(plan)
						}
					}
					if operation == "search" {
						_, err := client.shardClient.Search(ctx, &ShardSearchRequest{VChannel: read.vchannel, Req: &internalpb.SearchRequest{CollectionID: 100}, MVCC: read.mvcc, BarrierMVCC: read.barrierMVCC, OnPlan: observe, awaitPlans: await, Reducer: newLegacySearchCollector()})
						return err
					}
					_, err := client.shardClient.Query(ctx, &ShardQueryRequest{VChannel: read.vchannel, Req: &internalpb.RetrieveRequest{CollectionID: 100}, MVCC: read.mvcc, BarrierMVCC: read.barrierMVCC, OnPlan: observe, awaitPlans: await, Reducer: newLegacyQueryCollector()})
					return err
				})
				require.NoError(t, err)
				require.Zero(t, premature.Load())
				require.Equal(t, map[string]int{lineageS: 1, lineageT1: 1, lineageT2: 1, plainA: 1}, arrivals)
				require.Equal(t, map[string]int{lineageT1: 1, lineageT2: 1}, notifications)
				require.True(t, proto.Equal(sourceMVCC(110, 110, 110), planner.planRequests(lineageS)[0].GetQueryPlanMvcc()))
				for _, target := range []string{lineageT1, lineageT2} {
					requests := planner.planRequests(target)
					want := 1
					if rejectFirst && target == lineageT1 {
						want = 2
					}
					require.Len(t, requests, want)
					for _, req := range requests {
						require.EqualValues(t, 110, req.GetBarrierMvcc())
					}
					if want == 2 {
						require.EqualValues(t, 2, requests[1].GetShardId().GetReplicaId())
					}
				}
			})
		}
	}
}

func TestLineagePostBarrierOverloadDoesNotReplan(t *testing.T) {
	for _, policy := range []string{"disabled", "both"} {
		for _, operation := range []string{"search", "query", "two_stage"} {
			for _, overload := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/overload=%t", policy, operation, overload), func(t *testing.T) {
					planner := newBarrierTestPlanner()
					if operation == "two_stage" {
						enableTwoStageSearch(t)
						planner.twoStage = true
					}
					var failure error = viewerror.NewViewInvalidated("admitted view retired")
					if overload {
						failure = viewerror.NewGRPCStatusFromError(merr.WrapErrTooManyRequests(10)).Err()
					}
					var filters atomic.Int32
					workers := &legacyServiceClient{
						searchOnView: func(_ context.Context, _ qviews.WorkNode, req *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
							if req.GetExecutionOptions().GetFilterOnly() {
								filters.Add(1)
							}
							if req.GetShardId().GetVchannel() == lineageT1 {
								return nil, failure
							}
							return &viewpb.SearchOnViewResponse{LegacyResults: &internalpb.SearchResults{Status: merr.Success()}}, nil
						},
						queryOnView: func(_ context.Context, _ qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
							if req.GetShardId().GetVchannel() == lineageT1 {
								return nil, failure
							}
							return &viewpb.QueryOnViewResponse{LegacyResults: &internalpb.RetrieveResults{Status: merr.Success()}}, nil
						},
					}
					client := newBarrierTestClient(t, planner, workers, barrierTestShards("lineage"), barrierTestPolicy(policy))
					ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
					defer cancel()
					var err error
					if operation == "query" {
						_, err = client.Query(ctx, &LegacyQueryRequest{Req: &internalpb.RetrieveRequest{CollectionID: 100}})
					} else {
						_, err = client.Search(ctx, &LegacySearchRequest{Req: &internalpb.SearchRequest{CollectionID: 100, Nq: 1, Topk: 1, MetricType: "IP"}})
					}
					require.NoError(t, ctx.Err(), "failure must return before the caller deadline")
					if overload {
						require.True(t, isOverloadErr(err), "%v", err)
					} else {
						require.ErrorIs(t, err, merr.ErrQueryViewNotReady)
					}
					if operation == "two_stage" {
						require.Positive(t, filters.Load())
					}
					for _, shard := range barrierTestShards("lineage") {
						requests := planner.planRequests(shard.VChannel)
						require.Len(t, requests, 1, "no replacement plan after admission")
						require.EqualValues(t, 1, requests[0].GetShardId().GetReplicaId())
					}
				})
			}
		}
	}
}
