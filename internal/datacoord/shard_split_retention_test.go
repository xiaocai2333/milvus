// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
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

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/datacoord/split"
	"github.com/milvus-io/milvus/internal/dataview"
	catalogkv "github.com/milvus-io/milvus/internal/metastore/kv/datacoord"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// The source and both targets live on different PChannels. A retained
// pre-adoption DataView conservatively protects the targets' Delete streams
// from the switch. No serving QueryView is created by this fixture.
// Exercise the real split callback, persisted Store, DataView mutations/GC and
// retention RPC together; the release prerequisite certificates are covered by
// TestSplitNoDeletePinReleaseRequiresRealFlushedCertificate.
func TestSplitDataViewRetentionAcrossAdoptionAndRecovery(t *testing.T) {
	for _, restartAt := range []string{"live", "window", "adopted", "released"} {
		t.Run(restartAt, func(t *testing.T) {
			ctx := t.Context()
			catalog := catalogkv.NewCatalog(meta.NewMetaMemoryKV(), "", "")
			store, err := split.NewStore(ctx, catalog)
			require.NoError(t, err)
			s := &Server{splitStore: store}
			s.stateCode.Store(commonpb.StateCode_Healthy)
			options := []dataview.Option{dataview.WithPendingTransformProjector(
				func(_ context.Context, view *viewpb.DataViewOfCollection) (map[string]uint64, error) {
					return s.splitTransformPins(s.splitStore, view, nil), nil
				})}
			managerCtx, cancelManager := context.WithCancel(ctx)
			t.Cleanup(func() { cancelManager() })
			s.dataViewManager, err = dataview.RecoverManager(managerCtx, catalog,
				func(context.Context, int64) (bool, error) { return true, nil },
				nil, nil, nil, options...)
			require.NoError(t, err)
			_, err = s.dataViewManager.OnCreateCollection(ctx, dataview.CreateCollectionDataViewEvent{
				CollectionID: 100, VChannels: []string{splitTestSource},
				TransformStarts: map[string]uint64{splitTestSource: 50},
			})
			require.NoError(t, err)
			segment := func(id int64, channel string, cursor uint64) dataview.LoadableSegment {
				return dataview.LoadableSegment{SegmentID: id, VChannel: channel, PartitionID: 1,
					ManifestVersion: 1, TransformStartAfterTimetick: cursor, RowNum: 1}
			}
			flush := func(segments []dataview.LoadableSegment, bounds map[string]uint64) {
				view, commit, abort, err := s.dataViewManager.PrepareFlush(ctx, dataview.FlushDataViewEvent{
					CollectionID: 100, Segments: segments, GrowingTransformStarts: bounds,
				})
				require.NoError(t, err)
				defer abort()
				require.NoError(t, catalog.SaveDataView(ctx, view))
				commit()
			}
			flush([]dataview.LoadableSegment{segment(10, splitTestSource, 50)}, nil)
			_, result := splitTestMessage(7)
			require.NoError(t, s.SplitShardAckHook(ctx, result))
			old, err := s.dataViewManager.Latest(ctx, 100)
			require.NoError(t, err)
			oldVersion := old.Version()
			var source *viewpb.DataViewOfShard
			for _, shard := range old.DataView().GetShards() {
				if shard.GetVchannel() == splitTestSource {
					source = shard
				}
			}
			require.NotNil(t, source)
			require.EqualValues(t, 100, source.GetLineage().GetSwitchTimetick())
			require.ElementsMatch(t, []string{splitTestTarget1, splitTestTarget2}, source.GetLineage().GetVchannels())
			t.Cleanup(func() {
				if old != nil {
					old.Deref()
				}
			})
			retention := func(channel string, want uint64) {
				resp, err := s.GetDataViewRetention(ctx, &datapb.GetDataViewRetentionRequest{
					Pchannel: funcutil.ToPhysicalChannel(channel),
				})
				require.NoError(t, err)
				require.NoError(t, merr.Error(resp.GetStatus()))
				if want == 0 {
					require.Empty(t, resp.GetCollectionIds())
					return
				}
				require.Equal(t, []int64{100}, resp.GetCollectionIds())
				require.Len(t, resp.GetVchannelIndices(), 1)
				require.Equal(t, channel, funcutil.GetVirtualChannel(funcutil.ToPhysicalChannel(channel), 100, int(resp.GetVchannelIndices()[0])))
				require.Equal(t, []uint64{want}, resp.GetTransformStartAfterTimeticks())
			}
			latestFrontier := func(channel string, want uint64) {
				ref, err := s.dataViewManager.Latest(ctx, 100)
				require.NoError(t, err)
				defer ref.Deref()
				for _, shard := range ref.DataView().GetShards() {
					if shard.GetVchannel() == channel {
						require.Equal(t, want, min(shard.GetGrowingTransformStartAfterTimetick(), shard.GetCompactedTransformStartAfterTimetick()))
						return
					}
				}
				t.Fatalf("latest DataView has no shard %s", channel)
			}
			recoverAt := func(stage string) {
				if restartAt != stage {
					return
				}
				// Match initMeta's ordering: recover the pin owner before the
				// DataView manager can expose or reconcile persisted versions.
				cancelManager()
				managerCtx, cancelManager = context.WithCancel(ctx)
				s.splitStore, err = split.NewStore(ctx, catalog)
				require.NoError(t, err)
				old.Deref()
				old = nil
				s.dataViewManager, err = dataview.RecoverManager(managerCtx, catalog,
					func(context.Context, int64) (bool, error) { return true, nil },
					nil, nil, nil, options...)
				require.NoError(t, err)
				retention(splitTestTarget1, 100)
				old, err = s.dataViewManager.Get(ctx, 100, oldVersion)
				require.NoError(t, err)
				require.NotNil(t, old)
			}

			// An older pre-declaration snapshot omits the targets; the SN
			// keeps their origin pins until a frontier can be reported.
			retention(splitTestTarget1, 0)
			require.NoError(t, s.dataViewManager.GarbageCollect(ctx, 100, 1))
			retention(splitTestSource, 50)
			retention(splitTestTarget1, 100)
			retention(splitTestTarget2, 100)
			recoverAt("window")
			flush([]dataview.LoadableSegment{segment(20, splitTestTarget1, 180)}, map[string]uint64{splitTestTarget1: 250})
			latestFrontier(splitTestTarget1, 100)

			view, commit, abort, err := s.dataViewManager.PrepareAdoptSplit(ctx, dataview.AdoptSplitDataViewEvent{
				CollectionID: 100, Source: splitTestSource,
				Moves: []dataview.SplitAdoptionMove{{SegmentID: 10, VChannel: splitTestTarget1, TransformStartAfterTimetick: 100}},
			})
			require.NoError(t, err)
			defer abort()
			for _, shard := range view.GetShards() {
				require.NotEqual(t, splitTestSource, shard.GetVchannel())
			}
			require.NoError(t, catalog.SaveDataView(ctx, view))
			commit()
			require.NoError(t, s.splitStore.MarkSourceAcked(ctx, 7, 100, splitTestSource, nil, nil, false))
			require.NoError(t, s.splitStore.Advance(ctx, 7, datapb.SplitShardTaskState_SplitShardTaskAdopted))
			recoverAt("adopted")
			require.False(t, s.splitStore.Get(7).GetPinsReleased())
			folded := []dataview.LoadableSegment{segment(10, splitTestTarget1, 220), segment(20, splitTestTarget1, 220)}
			bounds := map[string]uint64{splitTestTarget1: 300, splitTestTarget2: 300}
			flush(folded, bounds)
			latestFrontier(splitTestTarget1, 100)
			latestFrontier(splitTestTarget2, 100)

			// Model the durable release after every adopted base has folded
			// the fixed history boundary. The protocol requires g1 QueryViews
			// to leave service before release; only an immutable DataViewRef
			// remains held here to check its conservative GC protection.
			require.NoError(t, s.splitStore.ResumeL0(ctx, 7))
			require.NoError(t, s.splitStore.ReleasePins(ctx, 7))
			flush(folded, bounds)
			latestFrontier(splitTestTarget1, 220)
			latestFrontier(splitTestTarget2, 300)
			recoverAt("released")
			require.True(t, s.splitStore.Get(7).GetPinsReleased())
			require.NoError(t, s.dataViewManager.GarbageCollect(ctx, 100, 1))
			retention(splitTestSource, 50)
			retention(splitTestTarget1, 100)
			retention(splitTestTarget2, 100)
			old.Deref()
			old = nil
			require.NoError(t, s.dataViewManager.GarbageCollect(ctx, 100, 1))
			retention(splitTestSource, 0)
			retention(splitTestTarget1, 220)
			retention(splitTestTarget2, 300)
		})
	}
}
