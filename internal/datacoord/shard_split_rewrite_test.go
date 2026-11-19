// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package datacoord

import (
	"context"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/datacoord/allocator"
	"github.com/milvus-io/milvus/internal/datacoord/compaction"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/dataview"
	"github.com/milvus-io/milvus/internal/distributed/streaming"
	kvstreamingnode "github.com/milvus-io/milvus/internal/metastore/kv/streamingnode"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/streamingpb"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func TestShardSplitAdoptionCommitFailureAndReplay(t *testing.T) {
	previousWAL := streaming.WAL()
	streaming.SetupNoopWALForTest()
	t.Cleanup(func() { streaming.SetWALForTest(previousWAL) })
	ctx := context.Background()
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	store, _ := newSplitTestStore(t)
	record := splitTestRecord(7)
	_, err = store.Record(ctx, record)
	require.NoError(t, err)
	require.NoError(t, store.MarkSourceAcked(ctx, 7, 100, splitTestSource, nil, nil, false))
	require.NoError(t, store.Advance(ctx, 7, datapb.SplitShardTaskState_SplitShardTaskRewriteDone))
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{ID: 10, CollectionID: 100, PartitionID: 1, InsertChannel: splitTestSource, SplitTarget: splitTestTarget1, Level: datapb.SegmentLevel_L1, State: commonpb.SegmentState_Flushed, NumOfRows: 1, TransformStartAfterTimetick: 50})))
	catalog := mt.Catalog.(dataview.Catalog)
	dv, err := dataview.RecoverManager(ctx, catalog, func(context.Context, int64) (bool, error) { return true, nil }, nil, nil, nil)
	require.NoError(t, err)
	_, err = dv.OnCreateCollection(ctx, dataview.CreateCollectionDataViewEvent{CollectionID: 100, VChannels: []string{splitTestSource}, TransformStarts: map[string]uint64{splitTestSource: 50}})
	require.NoError(t, err)
	next, commit, _, err := dv.PrepareFlush(ctx, dataview.FlushDataViewEvent{CollectionID: 100, Segments: []dataview.LoadableSegment{{SegmentID: 10, VChannel: splitTestSource, PartitionID: 1, TransformStartAfterTimetick: 50, RowNum: 1}}})
	require.NoError(t, err)
	require.NoError(t, catalog.SaveDataView(ctx, next))
	commit()
	_, err = dv.DeclareShards(ctx, dataview.DeclareShardsDataViewEvent{CollectionID: 100, VChannels: []string{splitTestTarget1, splitTestTarget2}, TransformStarts: map[string]uint64{splitTestTarget1: 100, splitTestTarget2: 100}})
	require.NoError(t, err)
	server := &Server{meta: mt, splitStore: store, dataViewManager: dv}
	failure := merr.WrapErrServiceUnavailableMsg("injected adoption commit failure")
	patch := mockey.Mock(mockey.GetMethod(mt.Catalog, "CommitSplitAdoption")).Return(failure).Build()
	defer patch.UnPatch()
	err = server.AdoptShardSplit(ctx, 7)
	require.ErrorIs(t, err, failure)
	patch.UnPatch()
	require.Equal(t, splitTestSource, mt.GetSegment(ctx, 10).GetInsertChannel())
	require.Equal(t, datapb.SplitShardTaskState_SplitShardTaskRewriteDone, store.Get(7).GetState())
	require.NoError(t, server.AdoptShardSplit(ctx, 7))
	segment := mt.GetSegment(ctx, 10)
	require.Equal(t, splitTestTarget1, segment.GetInsertChannel())
	require.Empty(t, segment.GetSplitTarget())
	require.EqualValues(t, 100, segment.GetTransformStartAfterTimetick())
	require.True(t, store.IsL0CompactionSuspended(splitTestTarget1))
	require.NotEmpty(t, store.TransformPins(100))
	require.NoError(t, server.AdoptShardSplit(ctx, 7), "already adopted is idempotent")
	streaming.SetWALForTest(&pinFlushWAL{appendFn: func(context.Context, message.MutableMessage) (*types.AppendResult, error) {
		return &types.AppendResult{TimeTick: 150}, nil
	}})
	require.NoError(t, server.ResumeShardSplitL0(ctx, 7))
	require.False(t, store.IsL0CompactionSuspended(splitTestTarget1))
	done, err := server.ReleaseShardSplitPins(ctx, 7)
	require.NoError(t, err)
	require.False(t, done, "history cursor has not advanced beyond pin")
	mt.StreamingNodeCatalog = kvstreamingnode.NewCataLog(nil)
	proof := mockey.Mock(mockey.GetMethod(mt.StreamingNodeCatalog, "GetVChannelBase")).Return(&streamingpb.VChannelMeta{TransformMaterializedTimeTick: 150}, nil).Build()
	defer proof.UnPatch()
	done, err = server.ReleaseShardSplitPins(ctx, 7)
	require.NoError(t, err)
	require.True(t, done, "a no-delete target can release its pin using a materialized prefix")
	require.EqualValues(t, 150, mt.GetSegment(ctx, 10).GetTransformStartAfterTimetick())
	require.Empty(t, store.TransformPins(100))
}

func TestSplitL0ProtectedBeforeCallbackAndUntilG2(t *testing.T) {
	ctx := context.Background()
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	mt.AddCollection(&meta.CollectionInfo{ID: 100, VChannelNames: []string{splitTestSource}})
	store, _ := newSplitTestStore(t)
	require.True(t, splitL0CompactionSuspended(mt, store, "p_999v0"), "collection callback may also be lagging")
	require.True(t, splitL0CompactionSuspended(mt, store, splitTestTarget1), "first L0 flush precedes callback on a secondary")
	require.False(t, splitL0CompactionSuspended(mt, store, splitTestSource))
	_, err = store.Record(ctx, splitTestRecord(7))
	require.NoError(t, err)
	require.True(t, splitL0CompactionSuspended(mt, store, splitTestTarget1))
	require.NoError(t, store.MarkSourceAcked(ctx, 7, 100, splitTestSource, nil, nil, false))
	require.NoError(t, store.Advance(ctx, 7, datapb.SplitShardTaskState_SplitShardTaskAdopted))
	require.True(t, splitL0CompactionSuspended(mt, store, splitTestTarget1))
	require.NoError(t, store.ResumeL0(ctx, 7))
	require.False(t, splitL0CompactionSuspended(mt, store, splitTestTarget1))
	require.False(t, splitL0CompactionSuspended(mt, store, splitTestSource), "source never stalls its own finite L0 work")
}

func TestSplitStagedCapacityAcceptsLargeSourceBeforeMessage(t *testing.T) {
	ctx := context.Background()
	mt, err := meta.NewMemoryMeta(t)
	require.NoError(t, err)
	require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{ID: 1, CollectionID: 100, InsertChannel: splitTestSource, State: commonpb.SegmentState_Flushed, Level: datapb.SegmentLevel_L1, Stats: &datapb.Statistics{InsertBinlogSize: 1 << 40}})))
	server := &Server{meta: mt}
	require.NoError(t, server.checkSplitRewriteCapacity(ctx, 100, splitTestSource))
}

func TestShardSplitRewriteCollectionTTL(t *testing.T) {
	for _, tc := range []struct {
		name       string
		properties []*commonpb.KeyValuePair
		wantTTL    int64
		wantError  bool
	}{
		{name: "configured", properties: []*commonpb.KeyValuePair{{Key: common.CollectionTTLConfigKey, Value: "60"}}, wantTTL: int64(time.Minute)},
		{name: "unset", wantTTL: -1},
		{name: "invalid", properties: []*commonpb.KeyValuePair{{Key: common.CollectionTTLConfigKey, Value: "invalid"}}, wantError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			mt, err := meta.NewMemoryMeta(t)
			require.NoError(t, err)
			mt.AddCollection(&meta.CollectionInfo{ID: 100, Properties: tc.properties})
			require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{ID: 10, CollectionID: 100, PartitionID: 1, InsertChannel: splitTestSource, Level: datapb.SegmentLevel_L1, State: commonpb.SegmentState_Flushed, NumOfRows: 1})))
			task := &datapb.SplitShardTask{
				TaskId: 7, CollectionId: 100, SourceVchannel: splitTestSource,
				State:          datapb.SplitShardTaskState_SplitShardTaskResidualFlushed,
				SwitchTimeTick: 100, RoutingModulus: 2,
				Targets: []*datapb.SplitShardTaskTarget{{Vchannel: splitTestTarget1, Residues: []uint64{0}}, {Vchannel: splitTestTarget2, Residues: []uint64{1}}},
			}
			alloc := allocator.NewMockAllocator(t)
			allocID := mockey.Mock(mockey.GetMethod(alloc, "AllocID")).Return(int64(1000), nil).Build()
			defer allocID.UnPatch()
			allocN := mockey.Mock(mockey.GetMethod(alloc, "AllocN")).Return(int64(2000), int64(3000), nil).Build()
			defer allocN.UnPatch()
			inspector := compaction.NewMockCompactionInspector(t)
			var queued *datapb.CompactionTask
			enqueue := mockey.Mock(mockey.GetMethod(inspector, "EnqueueCompaction")).To(func(_ *compaction.MockCompactionInspector, plan *datapb.CompactionTask) error {
				queued = plan
				return nil
			}).Build()
			defer enqueue.UnPatch()
			server := &Server{meta: mt, allocator: alloc, compactionInspector: inspector}
			err = server.rewriteShardSplit(ctx, task)
			if tc.wantError {
				require.Error(t, err)
				require.Nil(t, queued, "invalid TTL must not dispatch a rewrite")
				return
			}
			require.NoError(t, err)
			require.NotNil(t, queued)
			require.Equal(t, tc.wantTTL, queued.GetCollectionTtl())
			require.Equal(t, []int64{10}, queued.GetInputSegments())
			require.EqualValues(t, 100, queued.GetSplitRewrite().GetTtlCutoffTimetick())
		})
	}
}

type splitRewriteContextAllocator struct {
	allocator.Allocator
	legacyCalls int
	batch       func(context.Context, int64) (int64, int64, error)
}

func (a *splitRewriteContextAllocator) AllocN(n int64) (int64, int64, error) {
	a.legacyCalls++
	return 2000, 2000 + n, nil
}

func (a *splitRewriteContextAllocator) AllocNWithContext(ctx context.Context, n int64) (int64, int64, error) {
	return a.batch(ctx, n)
}

type splitRewriteContextInspector struct {
	compaction.CompactionInspector
	legacyCalls int
	enqueue     func(context.Context, *datapb.CompactionTask) error
}

func (i *splitRewriteContextInspector) EnqueueCompaction(*datapb.CompactionTask) error {
	i.legacyCalls++
	return nil
}

func (i *splitRewriteContextInspector) EnqueueCompactionWithContext(ctx context.Context, task *datapb.CompactionTask) error {
	return i.enqueue(ctx, task)
}

func TestShardSplitRewritePreservesCancellation(t *testing.T) {
	for _, stage := range []string{"batch_allocation", "enqueue"} {
		t.Run(stage, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			mt, err := meta.NewMemoryMeta(t)
			require.NoError(t, err)
			mt.AddCollection(&meta.CollectionInfo{ID: 100})
			require.NoError(t, mt.AddSegment(ctx, meta.NewSegmentInfo(&datapb.SegmentInfo{
				ID: 10, CollectionID: 100, PartitionID: 1, InsertChannel: splitTestSource,
				Level: datapb.SegmentLevel_L1, State: commonpb.SegmentState_Flushed, NumOfRows: 1,
			})))
			task := &datapb.SplitShardTask{
				TaskId: 7, CollectionId: 100, SourceVchannel: splitTestSource,
				State: datapb.SplitShardTaskState_SplitShardTaskResidualFlushed, SwitchTimeTick: 100, RoutingModulus: 2,
				Targets: []*datapb.SplitShardTaskTarget{{Vchannel: splitTestTarget1, Residues: []uint64{0}}, {Vchannel: splitTestTarget2, Residues: []uint64{1}}},
			}
			base := allocator.NewMockAllocator(t)
			base.EXPECT().AllocID(mock.Anything).Return(int64(1000), nil).Once()
			batchCalls, enqueueCalls := 0, 0
			alloc := &splitRewriteContextAllocator{Allocator: base, batch: func(got context.Context, n int64) (int64, int64, error) {
				batchCalls++
				require.Equal(t, ctx, got)
				if stage == "batch_allocation" {
					cancel()
					return 0, 0, got.Err()
				}
				return 2000, 2000 + n, nil
			}}
			inspector := &splitRewriteContextInspector{enqueue: func(got context.Context, _ *datapb.CompactionTask) error {
				enqueueCalls++
				require.Equal(t, ctx, got)
				cancel()
				return got.Err()
			}}
			server := &Server{meta: mt, allocator: alloc, compactionInspector: inspector}
			err = server.rewriteShardSplit(ctx, task)
			require.ErrorIs(t, err, context.Canceled)
			require.Equal(t, 1, batchCalls)
			if stage == "enqueue" {
				require.Equal(t, 1, enqueueCalls)
			} else {
				require.Zero(t, enqueueCalls)
			}
			require.Zero(t, alloc.legacyCalls)
			require.Zero(t, inspector.legacyCalls)
		})
	}
}
