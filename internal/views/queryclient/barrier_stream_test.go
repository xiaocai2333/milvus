package queryclient

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	queryreducestream "github.com/milvus-io/milvus/internal/util/queryutil/reduce_stream"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/views/queryclient/resolver"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/internal/views/viewerror"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// A real stream carries the admitted snapshot through setup and every Recv.
// Overload cannot reopen a shard, even before its first externally visible row.
func TestLineageStreamOverloadKeepsAdmittedPlans(t *testing.T) {
	for _, operation := range []string{"search", "query", "hybrid"} {
		for _, stage := range []string{"setup", "before_data", "buffered", "emitted"} {
			t.Run(operation+"/"+stage, func(t *testing.T) {
				planner := newBarrierTestPlanner()
				failure := viewerror.NewGRPCStatusFromError(merr.WrapErrTooManyRequests(10)).Err()
				var mu sync.Mutex
				var queryWorkers []*fakeQueryStream
				var searchWorkers []*fakeSearchStream
				executed := map[string]*viewpb.QueryPlanMVCC{}
				healthyOpened, waitingOpen := make(chan struct{}), make(chan struct{})
				var healthyOnce, waitingOnce sync.Once
				var canceledOpen atomic.Int32
				beforeOpen := func(ctx context.Context, channel string, mvcc *viewpb.QueryPlanMVCC) error {
					mu.Lock()
					executed[channel] = proto.Clone(mvcc).(*viewpb.QueryPlanMVCC)
					mu.Unlock()
					if stage != "setup" {
						return nil
					}
					switch channel {
					case lineageT2:
						waitingOnce.Do(func() { close(waitingOpen) })
						<-ctx.Done()
						canceledOpen.Add(1)
						return ctx.Err()
					case lineageT1:
						for _, signal := range []<-chan struct{}{healthyOpened, waitingOpen} {
							select {
							case <-signal:
							case <-ctx.Done():
								return ctx.Err()
							}
						}
						return failure
					}
					return nil
				}
				workers := &legacyServiceClient{
					queryOnViewStream: func(ctx context.Context, _ qviews.WorkNode, req *viewpb.QueryOnViewRequest) (queryreducestream.ReduceStream, error) {
						channel := req.GetShardId().GetVchannel()
						if err := beforeOpen(ctx, channel, req.GetMvcc()); err != nil {
							return nil, err
						}
						worker := &fakeQueryStream{ctx: ctx}
						id := map[string]int64{lineageS: 1, lineageT1: 2, lineageT2: 3}[channel]
						if channel != lineageT1 || stage != "before_data" {
							worker.recv = append(worker.recv, fakeQueryStreamRecv{chunk: newTestQueryChunk([]int64{id, id + 3, id + 6})})
						}
						if channel == lineageT1 {
							worker.recv = append(worker.recv, fakeQueryStreamRecv{err: failure})
						}
						mu.Lock()
						queryWorkers = append(queryWorkers, worker)
						mu.Unlock()
						if channel == lineageS {
							healthyOnce.Do(func() { close(healthyOpened) })
						}
						return worker, nil
					},
					searchOnViewStream: func(ctx context.Context, _ qviews.WorkNode, req *viewpb.SearchOnViewRequest) (searchreducestream.ReduceStream, error) {
						channel := req.GetShardId().GetVchannel()
						if err := beforeOpen(ctx, channel, req.GetMvcc()); err != nil {
							return nil, err
						}
						worker := &fakeSearchStream{ctx: ctx}
						id := map[string]int64{lineageS: 1, lineageT1: 2, lineageT2: 3}[channel]
						if channel != lineageT1 || stage != "before_data" {
							chunk := newTestSearchChunk(req.GetLegacyReq().GetTopk(), []int64{id, id + 3, id + 6}, []float32{1, .8, .6})
							chunk.MetricType = req.GetLegacyReq().GetMetricType()
							worker.recv = append(worker.recv, fakeSearchStreamRecv{chunk: chunk})
						}
						if channel == lineageT1 {
							worker.recv = append(worker.recv, fakeSearchStreamRecv{err: failure})
						}
						mu.Lock()
						searchWorkers = append(searchWorkers, worker)
						mu.Unlock()
						if channel == lineageS {
							healthyOnce.Do(func() { close(healthyOpened) })
						}
						return worker, nil
					},
				}
				client := newBarrierTestClient(t, planner, workers, lineageShards(), barrierTestPolicy("disabled"))
				ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
				defer cancel()
				chunkBytes := 1
				if stage == "buffered" {
					chunkBytes = 1 << 20
				}
				var err error
				var emitted int
				var plans []ShardPlan
				if operation == "query" {
					var result *LegacyQueryResult
					result, err = client.Query(ctx, &LegacyQueryRequest{Req: &internalpb.RetrieveRequest{CollectionID: 100, Limit: 10, ConsistencyLevel: commonpb.ConsistencyLevel_Strong}, AllowStreaming: true, ReduceStreamChunkBytes: chunkBytes})
					if stage != "setup" {
						require.NoError(t, err)
						require.NotNil(t, result.Stream)
						for {
							chunk, recvErr := result.Stream.Recv()
							if recvErr != nil {
								err = recvErr
								break
							}
							emitted += len(chunk.GetIds().GetIntId().GetData())
						}
						require.NoError(t, result.Stream.Close())
						plans = result.GetPlans()
					}
				} else {
					req := &internalpb.SearchRequest{CollectionID: 100, Nq: 1, Topk: 10, MetricType: "IP", ConsistencyLevel: commonpb.ConsistencyLevel_Strong}
					if operation == "hybrid" {
						req = hybridStreamRequest()
						req.CollectionID = 100
						req.ConsistencyLevel = commonpb.ConsistencyLevel_Strong
						for _, sub := range req.SubReqs {
							sub.Topk = 10
						}
					}
					var result *LegacySearchResult
					result, err = client.Search(ctx, &LegacySearchRequest{Req: req, AllowStreaming: true, ReduceStreamChunkBytes: chunkBytes})
					if stage != "setup" {
						require.NoError(t, err)
						streams := result.SubStreams
						if operation == "hybrid" {
							require.NotEmpty(t, streams)
						} else {
							require.NotNil(t, result.Stream)
							streams = []searchreducestream.ReduceStream{result.Stream}
						}
						for _, stream := range streams {
							for {
								chunk, recvErr := stream.Recv()
								if recvErr != nil {
									require.True(t, isOverloadErr(recvErr), "%v", recvErr)
									err = recvErr
									break
								}
								emitted += len(chunk.GetResultData().GetIds().GetIntId().GetData())
							}
							require.NoError(t, stream.Close())
						}
						plans = result.GetPlans()
					}
				}
				require.NoError(t, ctx.Err())
				require.True(t, isOverloadErr(err), "%v", err)
				if stage == "emitted" {
					require.Positive(t, emitted)
				}
				if stage == "buffered" || stage == "before_data" {
					require.Zero(t, emitted)
				}
				if stage == "setup" {
					require.Positive(t, canceledOpen.Load())
				}
				for _, shard := range lineageShards() {
					requests := planner.planRequests(shard.VChannel)
					require.Len(t, requests, 1)
					require.EqualValues(t, 1, requests[0].GetShardId().GetReplicaId())
					if shard.VChannel != lineageS {
						require.EqualValues(t, 110, requests[0].GetBarrierMvcc())
					}
				}
				require.True(t, proto.Equal(sourceMVCC(110, 110, 110), executed[lineageS]))
				for _, plan := range plans {
					require.True(t, proto.Equal(executed[plan.ShardID.VChannel], plan.Mvcc))
				}
				for _, worker := range queryWorkers {
					require.Equal(t, 1, worker.closeCount())
					require.Error(t, worker.ctx.Err())
				}
				for _, worker := range searchWorkers {
					require.Equal(t, 1, worker.closeCount())
					require.Error(t, worker.ctx.Err())
				}
			})
		}
	}
}

type barrierRetainedResolver struct {
	legacyResolver
	calls atomic.Int32
}

func (r *barrierRetainedResolver) ResolveVChannels(context.Context, int64) ([]string, error) {
	r.calls.Add(1)
	return nil, merr.WrapErrServiceInternalMsg("retained requery rediscovered shards")
}

func TestLineageAdaptiveRequeryRetainsPlans(t *testing.T) {
	for _, scenario := range []string{"success", "overload", "retired"} {
		t.Run(scenario, func(t *testing.T) {
			planner := newBarrierTestPlanner()
			shards := lineageShards()
			plans := make([]ShardPlan, len(shards))
			for i, shard := range shards {
				mvcc := &viewpb.QueryPlanMVCC{GrowingTimetick: 110, TransformingTimetick: 110}
				if i == 0 {
					mvcc = sourceMVCC(110, 110, 110)
				}
				node := qviews.NewQueryNode(int64(i + 11))
				plans[i] = ShardPlan{ShardID: qviews.ShardID{VChannel: shard.VChannel, ReplicaID: 2}, Version: &viewpb.QueryViewVersion{QueryVersion: 7}, Mvcc: mvcc, WorkNodes: []qviews.WorkNode{node}, Selections: []*viewpb.QueryPlanWorkNode{{Node: &viewpb.QueryPlanWorkNode_QueryNode{QueryNode: &viewpb.QueryWorkNode{NodeId: node.ID}}, SegmentSelection: &viewpb.SegmentSelection{SegmentIds: []int64{int64(777 + i)}, Mode: viewpb.SegmentSelection_Include}}}}
			}
			var calls atomic.Int32
			workers := &legacyServiceClient{queryOnView: func(_ context.Context, _ qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
				calls.Add(1)
				index := map[string]int{lineageS: 0, lineageT1: 1, lineageT2: 2}[req.GetShardId().GetVchannel()]
				plan := plans[index]
				require.True(t, proto.Equal(plan.Mvcc, req.GetMvcc()))
				require.True(t, proto.Equal(plan.Version, req.GetVersion()))
				require.True(t, proto.Equal(plan.Selections[0].GetSegmentSelection(), req.GetSegmentSelection()))
				require.EqualValues(t, 2, req.GetShardId().GetReplicaId())
				if index == 0 && scenario != "success" {
					if scenario == "overload" {
						return nil, viewerror.NewGRPCStatusFromError(merr.WrapErrTooManyRequests(10)).Err()
					}
					return nil, viewerror.NewViewInvalidated("retained source retired")
				}
				return &viewpb.QueryOnViewResponse{LegacyResults: newTestQueryChunk([]int64{int64(index + 1)})}, nil
			}}
			client := newBarrierTestClient(t, planner, workers, shards, barrierTestPolicy("both"))
			discovery := &barrierRetainedResolver{}
			client.shardResolver = discovery
			result, err := client.Query(t.Context(), &LegacyQueryRequest{Req: &internalpb.RetrieveRequest{CollectionID: 100, Limit: 10}, Plans: plans, AllowStreaming: true})
			switch scenario {
			case "success":
				require.NoError(t, err)
				require.Nil(t, result.Stream)
				require.Equal(t, plans, result.Plans)
				require.Len(t, result.Results, 3)
			case "overload":
				require.True(t, isOverloadErr(err), "%v", err)
			case "retired":
				require.ErrorIs(t, err, merr.ErrQueryViewNotReady)
			}
			require.LessOrEqual(t, calls.Load(), int32(3), "one dispatch per retained plan, with no local retry")
			require.Zero(t, discovery.calls.Load())
			for _, shard := range shards {
				require.Empty(t, planner.planRequests(shard.VChannel))
			}
		})
	}
}

// A barrier request must not turn adaptive behavior off for the next request
// served by the same client. Streaming-allowed barrier reads remain batch.
func TestBarrierRequestDoesNotDisableAdaptivePolicy(t *testing.T) {
	for _, policy := range []string{"weighted", "hedge", "both"} {
		for _, operation := range []string{"search", "query"} {
			t.Run(fmt.Sprintf("%s/%s", policy, operation), func(t *testing.T) {
				planner := newBarrierTestPlanner()
				shards := []resolver.Shard{{VChannel: plainA, LoadInfoVersion: 10}}
				var ordinary atomic.Bool
				var calls atomic.Int32
				primaryStarted, primaryDone := make(chan struct{}), make(chan struct{})
				var primaryOnce sync.Once
				cfg := barrierTestPolicy(policy)
				wait := func(ctx context.Context, replica int64) error {
					calls.Add(1)
					if ordinary.Load() && cfg.HedgeEnabled && replica == 1 {
						primaryOnce.Do(func() { close(primaryStarted) })
						<-ctx.Done()
						close(primaryDone)
						return ctx.Err()
					}
					return nil
				}
				workers := &legacyServiceClient{
					searchOnView: func(ctx context.Context, _ qviews.WorkNode, req *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
						if err := wait(ctx, req.GetShardId().GetReplicaId()); err != nil {
							return nil, err
						}
						return &viewpb.SearchOnViewResponse{LegacyResults: newTestSearchChunk(1, []int64{req.GetShardId().GetReplicaId()}, []float32{1})}, nil
					},
					queryOnView: func(ctx context.Context, _ qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
						if err := wait(ctx, req.GetShardId().GetReplicaId()); err != nil {
							return nil, err
						}
						return &viewpb.QueryOnViewResponse{LegacyResults: newTestQueryChunk([]int64{req.GetShardId().GetReplicaId()})}, nil
					},
				}
				client := newBarrierTestClient(t, planner, workers, shards, cfg)
				run := func(ctx context.Context) (int64, error) {
					if operation == "query" {
						result, err := client.Query(ctx, &LegacyQueryRequest{Req: &internalpb.RetrieveRequest{CollectionID: 100, Limit: 1}, AllowStreaming: true})
						if err != nil {
							return 0, err
						}
						require.Nil(t, result.Stream)
						require.Len(t, result.Results, 1)
						return result.Results[0].GetIds().GetIntId().GetData()[0], nil
					}
					result, err := client.Search(ctx, &LegacySearchRequest{Req: &internalpb.SearchRequest{CollectionID: 100, Nq: 1, Topk: 1, MetricType: "IP"}, AllowStreaming: true})
					if err != nil {
						return 0, err
					}
					require.Nil(t, result.Stream)
					require.Empty(t, result.SubStreams)
					require.Len(t, result.Results, 1)
					return result.Results[0].GetResultData().GetIds().GetIntId().GetData()[0], nil
				}
				_, err := run(t.Context())
				require.NoError(t, err)
				require.EqualValues(t, 1, calls.Load())
				ordinary.Store(true)
				client.shardResolver.(*lineageTestResolver).shards = []resolver.Shard{{VChannel: plainA}}
				// Give the ordinary request the same deterministic initial selection.
				route := client.shardClient.replicas.channels[plainA]
				route.mu.Lock()
				route.next = 0
				route.mu.Unlock()
				ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
				defer cancel()
				id, err := run(ctx)
				require.NoError(t, err)
				if cfg.LatencyWeighted {
					client.shardClient.selection.mu.Lock()
					feedbackKeys := len(client.shardClient.selection.keys)
					client.shardClient.selection.mu.Unlock()
					require.Positive(t, feedbackKeys, "ordinary reads must still collect adaptive feedback")
				}
				if cfg.HedgeEnabled {
					require.EqualValues(t, 2, id)
					select {
					case <-primaryStarted:
					default:
						t.Fatal("ordinary primary was not dispatched")
					}
					cancel()
					select {
					case <-primaryDone:
					case <-time.After(time.Second):
						t.Fatal("losing primary did not stop on caller cancellation")
					}
				}
				require.Equal(t, cfg, client.shardClient.replicaSelectionConfig())
			})
		}
	}
}
