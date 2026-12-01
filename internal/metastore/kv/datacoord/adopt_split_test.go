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
	"strings"
	"testing"

	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/kv/mocks"
	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/pkg/v3/kv/predicates"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func TestAtomicAdoptionRejectsOversizedTxnBeforeWriting(t *testing.T) {
	for _, largePayload := range []bool{false, true} {
		t.Run(map[bool]string{false: "ops", true: "bytes"}[largePayload], func(t *testing.T) {
			kv := mocks.NewMetaKv(t)
			if !largePayload {
				kv.EXPECT().MaxTxnOps().Return(1).Maybe()
			}
			// No persistence expectations: a chunked write would fail this test.
			catalog := NewCatalog(kv, "", "")
			segment := &datapb.SegmentInfo{ID: 1, CollectionID: 2, PartitionID: 3, State: commonpb.SegmentState_Flushed, InsertChannel: "target"}
			if largePayload {
				segment.InsertChannel = strings.Repeat("x", 1<<20)
			}
			err := catalog.Update(context.Background(), metastore.UpdateSegment(segment), metastore.UpdateAction{Type: metastore.ActionAdd, Entry: metastore.DataViewEntry{Atomic: true, DataView: &viewpb.DataViewOfCollection{CollectionId: 2, DataVersion: &viewpb.DataVersion{CompactVersion: 1}}}})
			require.Error(t, err)
		})
	}
}

func TestPagedDataViewUpdateConditionsDoNotPrewrite(t *testing.T) {
	view := &viewpb.DataViewOfCollection{
		CollectionId: 10, ShardSetEpoch: 2, DataVersion: &viewpb.DataVersion{CompactVersion: 1},
		Shards: []*viewpb.DataViewOfShard{{Vchannel: strings.Repeat("s", metadataPageBytes+1)}},
	}
	for _, scenario := range []string{"invalid_later_action", "invalid_unconditional_action", "unmet_condition", "conditional_op_limit", "conditional_success"} {
		t.Run(scenario, func(t *testing.T) {
			store := mocks.NewMetaKv(t)
			pageWrites := 0
			store.EXPECT().Save(mock.Anything, mock.Anything, mock.Anything).
				RunAndReturn(func(context.Context, string, string) error { pageWrites++; return nil }).Maybe()
			limit := 128
			if scenario == "conditional_op_limit" {
				limit = 2 // The two roots fit; their pages must join the conditional txn.
			}
			store.EXPECT().MaxTxnOps().Return(limit).Maybe()
			group := newTestCatalogGroup()
			action := metastore.UpdateAction{Type: metastore.ActionAdd, Entry: group}.If(metastore.NotExist())
			if scenario == "invalid_later_action" {
				action = metastore.SaveSegmentChangeGroup(group).If(metastore.NotExist())
			}
			if scenario == "invalid_unconditional_action" {
				action = metastore.UpdateAction{Type: metastore.ActionUpdate, Entry: struct{}{}}
			}
			commits := 0
			store.EXPECT().MultiSaveAndRemove(mock.Anything, mock.Anything, mock.Anything, mock.Anything).
				RunAndReturn(func(_ context.Context, saves map[string]string, _ []string, preds ...predicates.Predicate) error {
					commits++
					require.Len(t, preds, 1)
					if scenario == "unmet_condition" {
						return predicates.ErrNotMet
					}
					require.Equal(t, "conditional_success", scenario)
					require.Len(t, saves, 4, "both pages and both roots must share the guarded transaction")
					return nil
				}).Maybe()
			err := NewCatalog(store, "", "").Update(t.Context(), metastore.SaveDataView(view), action)
			if scenario == "conditional_success" {
				require.NoError(t, err)
			} else {
				require.Error(t, err)
			}
			if scenario == "unmet_condition" {
				require.ErrorIs(t, err, predicates.ErrNotMet)
			}
			if scenario == "conditional_success" || scenario == "unmet_condition" {
				require.Equal(t, 1, commits)
			} else {
				require.Zero(t, commits)
			}
			require.Zero(t, pageWrites, "an Update must validate and guard page writes with its actions")
		})
	}
}

func TestPagedDataViewUnconditionalUpdateKeepsSmallPublication(t *testing.T) {
	for _, atomic := range []bool{false, true} {
		t.Run(map[bool]string{false: "large_flush", true: "atomic_locations"}[atomic], func(t *testing.T) {
			payloadBytes := 2 << 20
			if atomic {
				payloadBytes = 3 * metadataPageBytes // Within the existing Atomic payload budget.
			}
			view := &viewpb.DataViewOfCollection{
				CollectionId: 10, ShardSetEpoch: 2, DataVersion: &viewpb.DataVersion{CompactVersion: 1},
				Shards: []*viewpb.DataViewOfShard{{Vchannel: strings.Repeat("s", payloadBytes)}},
			}
			catalog, recorded, store := newRecordingCatalogWith(t, 2)
			store.EXPECT().Save(mock.Anything, mock.Anything, mock.Anything).
				RunAndReturn(func(_ context.Context, key, value string) error {
					require.LessOrEqual(t, len(value), metadataPageBytes)
					recorded.apply("Save", map[string]string{key: value}, nil)
					return nil
				}).Maybe()
			segment := &datapb.SegmentInfo{ID: 1, CollectionID: 10, PartitionID: 1, State: commonpb.SegmentState_Flushed}
			err := catalog.Update(t.Context(), metastore.UpdateSegment(segment), metastore.UpdateAction{
				Type: metastore.ActionAdd, Entry: metastore.DataViewEntry{Atomic: atomic, DataView: view},
			})
			require.NoError(t, err)
			calls := recorded.recorded()
			pages := (proto.Size(view) + metadataPageBytes - 1) / metadataPageBytes
			require.Greater(t, pages, 2)
			require.Len(t, calls, pages+1, "pages remain individually prepared before a small publication")
			last := calls[len(calls)-1]
			require.Equal(t, "MultiSaveAndRemove", last.op)
			require.Len(t, last.saves, 2)
			for _, value := range last.saves {
				require.Less(t, len(value), metadataPageBytes)
			}
			views, err := catalog.ListDataViews(t.Context(), 10)
			require.NoError(t, err)
			require.Len(t, views, 1)
			require.True(t, proto.Equal(view, views[0]))
		})
	}
}

func TestPagedDataViewPrepareFailureKeepsPublicationInvisible(t *testing.T) {
	view := &viewpb.DataViewOfCollection{
		CollectionId: 10, ShardSetEpoch: 2, DataVersion: &viewpb.DataVersion{CompactVersion: 1},
		Shards: []*viewpb.DataViewOfShard{{Vchannel: strings.Repeat("s", metadataPageBytes+1)}},
	}
	catalog, recorded, store := newRecordingCatalogWith(t, 2)
	failure := merr.WrapErrServiceUnavailableMsg("page preparation interrupted")
	pageCalls := 0
	store.EXPECT().Save(mock.Anything, mock.Anything, mock.Anything).
		RunAndReturn(func(_ context.Context, key, value string) error {
			pageCalls++
			if pageCalls == 2 {
				return failure
			}
			recorded.apply("Save", map[string]string{key: value}, nil)
			return nil
		})
	segment := &datapb.SegmentInfo{ID: 1, CollectionID: 10, PartitionID: 1, State: commonpb.SegmentState_Flushed}
	actions := []metastore.UpdateAction{metastore.UpdateSegment(segment), metastore.SaveDataView(view)}
	require.ErrorIs(t, catalog.Update(t.Context(), actions...), failure)
	views, err := catalog.ListDataViews(t.Context(), 10)
	require.NoError(t, err)
	require.Empty(t, views)
	calls := recorded.recorded()
	require.Len(t, calls, 1)
	require.Equal(t, "Save", calls[0].op, "only an unreachable page may have landed")
	require.NoError(t, catalog.Update(t.Context(), actions...), "retry prepares the same immutable pages")
	views, err = catalog.ListDataViews(t.Context(), 10)
	require.NoError(t, err)
	require.Len(t, views, 1)
	require.True(t, proto.Equal(view, views[0]))
}
