package balancer

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/dataview"
	datacatalog "github.com/milvus-io/milvus/internal/metastore/kv/datacoord"
	"github.com/milvus-io/milvus/internal/metastore/kv/queryview"
	"github.com/milvus-io/milvus/internal/views/coord/balancer/api"
	balancercache "github.com/milvus-io/milvus/internal/views/coord/balancer/cache"
	"github.com/milvus-io/milvus/internal/views/coord/coordview"
	"github.com/milvus-io/milvus/internal/views/coord/coordview/syncer"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// A published generation survives independently of the individual managers.
// This also represents a late Ensure racing with the preceding source teardown.
func TestGAP04PeriodicReconcileRemovesLateEmptySource(t *testing.T) {
	const target1, target2 = "target-a_1v1", "target-b_1v2"
	source := cacheShard(1, 10)
	latest := &viewpb.DataViewOfCollection{
		CollectionId: 1, ShardSetEpoch: 3, SchemaVersion: 1,
		DataVersion: &viewpb.DataVersion{StreamingVersion: 1, CompactVersion: 1},
		Shards:      []*viewpb.DataViewOfShard{{Vchannel: target1}, {Vchannel: target2}},
	}
	publication := &viewpb.ServingGeneration{
		CollectionId: 1, LoadInfoVersion: 10, ReadSchemaVersion: 1, ShardSetEpoch: 3,
		Shards: []*viewpb.DataViewOfShard{{Vchannel: target1}, {Vchannel: target2}},
	}
	patch := mockey.Mock((*datacatalog.Catalog).ListAllDataViews).Return([]*viewpb.DataViewOfCollection{latest}, nil).Build()
	defer patch.UnPatch()
	refs, err := dataview.RecoverManager(t.Context(), datacatalog.NewCatalog(nil, "", ""),
		func(context.Context, int64) (bool, error) { return true, nil }, nil, nil, nil)
	require.NoError(t, err)
	catalog := queryview.NewQueryViewCatalog(nil, "coord")
	for _, patch := range []*mockey.Mocker{
		mockey.Mock(mockey.GetMethod(catalog, "ListQueryViews")).Return([]*viewpb.QueryViewOfShard(nil), nil).Build(),
		mockey.Mock(mockey.GetMethod(catalog, "ListServingGenerations")).Return([]*viewpb.ServingGeneration{publication}, nil).Build(),
		mockey.Mock(mockey.GetMethod(catalog, "SaveQueryViews")).Return(nil).Build(),
		mockey.Mock((*stubSyncer).SyncViews).Return(nil).Build(),
	} {
		t.Cleanup(func() { patch.UnPatch() })
	}
	registry, err := coordview.RecoverShardViewRegistryWithDataViews(t.Context(), catalog, &stubSyncer{}, refs)
	require.NoError(t, err)
	t.Cleanup(registry.Close)
	cfg := cfgFor(1, 10, nil, nil)
	cfg.Version = 10
	cache := newTestCache(cfg)
	cache.PublishLoadConfig(1, cfg, 10)
	cache.PublishDataView(1, api.PrepareCollectionDataView(&CollectionDataView{
		CollectionID: 1, ShardSetEpoch: 3, SchemaVersion: 1,
		DataVersion: qviews.FromProtoDataVersion(latest.GetDataVersion()),
		Shards:      []*ShardDataView{{VChannel: target1}, {VChannel: target2}},
	}))
	t.Cleanup(registry.RegisterPublicationListener(cache.PublishShard))
	cache.MarkReady()
	registry.Ensure(source)
	require.NotNil(t, registry.Get(source))
	controller := NewDefaultBalancer(cache, registry, nil, nil)
	controller.Trigger()                  // The ordinary periodic full scan, without a query or split callback.
	_ = controller.Reconcile(t.Context()) // Target allocation may wait for worker capacity.
	require.Nil(t, registry.Get(source), "a complete published replacement must release even an empty resident source manager")
	require.NotContains(t, registry.CollectionShards(1), source)
	require.NotContains(t, registry.Snapshot().StatsMap(), source)
}

const (
	removedShardTarget1 = "target-a_1v1"
	removedShardTarget2 = "target-b_1v2"
)

func removedShardViews() (*viewpb.DataViewOfCollection, *viewpb.DataViewOfCollection, *viewpb.ServingGeneration) {
	source := cacheShard(1, 10)
	old := &viewpb.DataViewOfCollection{
		CollectionId: 1, ShardSetEpoch: 2, SchemaVersion: 1,
		DataVersion: &viewpb.DataVersion{StreamingVersion: 1},
		Shards: []*viewpb.DataViewOfShard{
			{Vchannel: source.VChannel, Lineage: &viewpb.QueryViewLineage{Vchannels: []string{removedShardTarget1, removedShardTarget2}, SwitchTimetick: 100},
				Partitions: []*viewpb.DataViewOfPartition{{PartitionId: 1, SegmentIds: []int64{1000}, SegmentManifestVersions: []int64{0}, SegmentTransformStartAfterTimeticks: []uint64{0}}}},
			{Vchannel: removedShardTarget1}, {Vchannel: removedShardTarget2},
		},
	}
	latest := &viewpb.DataViewOfCollection{
		CollectionId: 1, ShardSetEpoch: 3, SchemaVersion: 1,
		DataVersion: &viewpb.DataVersion{StreamingVersion: 1, CompactVersion: 1},
		Shards: []*viewpb.DataViewOfShard{
			{Vchannel: removedShardTarget1, Partitions: []*viewpb.DataViewOfPartition{{PartitionId: 1, SegmentIds: []int64{1000}, SegmentManifestVersions: []int64{0}, SegmentTransformStartAfterTimeticks: []uint64{0}}}},
			{Vchannel: removedShardTarget2},
		},
	}
	publication := &viewpb.ServingGeneration{
		CollectionId: 1, LoadInfoVersion: 10, ReadSchemaVersion: 1, ShardSetEpoch: 3,
		Shards: []*viewpb.DataViewOfShard{{Vchannel: removedShardTarget1}, {Vchannel: removedShardTarget2}},
	}
	return old, latest, publication
}

func removedShardData(view *viewpb.DataViewOfCollection) *CollectionDataView {
	if view == nil {
		return nil
	}
	data := &CollectionDataView{CollectionID: view.GetCollectionId(), ShardSetEpoch: view.GetShardSetEpoch(),
		SchemaVersion: view.GetSchemaVersion(), DataVersion: qviews.FromProtoDataVersion(view.GetDataVersion())}
	for _, shard := range view.GetShards() {
		entry := &ShardDataView{VChannel: shard.GetVchannel(), Lineage: shard.GetLineage()}
		for _, partition := range shard.GetPartitions() {
			part := &PartitionDataView{PartitionID: partition.GetPartitionId()}
			for _, id := range partition.GetSegmentIds() {
				part.Segments = append(part.Segments, &SegmentDataView{SegmentID: id, PartitionID: part.PartitionID, LogicalSize: 100})
			}
			entry.Partitions = append(entry.Partitions, part)
		}
		data.Shards = append(data.Shards, entry)
	}
	return api.PrepareCollectionDataView(data)
}

// Keep the recovered Registry, DataView references, controller and state
// machines real. Only the durable catalog and worker transport are substituted.
func removedShardFixture(t *testing.T, publication *viewpb.ServingGeneration, recovered []*viewpb.QueryViewOfShard,
	transport func(context.Context, syncer.SyncGroup) error, save func(context.Context, []*viewpb.QueryViewOfShard) error,
) (*coordview.ShardViewRegistry, *balancercache.Cache, *DefaultBalancer) {
	t.Helper()
	old, latest, _ := removedShardViews()
	patch := mockey.Mock((*datacatalog.Catalog).ListAllDataViews).Return([]*viewpb.DataViewOfCollection{old, latest}, nil).Build()
	t.Cleanup(func() { patch.UnPatch() })
	refs, err := dataview.RecoverManager(t.Context(), datacatalog.NewCatalog(nil, "", ""),
		func(context.Context, int64) (bool, error) { return true, nil }, nil, nil, nil)
	require.NoError(t, err)
	catalog := queryview.NewQueryViewCatalog(nil, "coord")
	var generations []*viewpb.ServingGeneration
	if publication != nil {
		generations = []*viewpb.ServingGeneration{proto.Clone(publication).(*viewpb.ServingGeneration)}
	}
	for _, patch := range []*mockey.Mocker{
		mockey.Mock(mockey.GetMethod(catalog, "ListQueryViews")).Return(recovered, nil).Build(),
		mockey.Mock(mockey.GetMethod(catalog, "ListServingGenerations")).Return(generations, nil).Build(),
		mockey.Mock(mockey.GetMethod(catalog, "SaveQueryViews")).To(func(ctx context.Context, views []*viewpb.QueryViewOfShard) error {
			if save != nil {
				return save(ctx, views)
			}
			return nil
		}).Build(),
		mockey.Mock((*stubSyncer).SyncViews).To(func(_ *stubSyncer, ctx context.Context, group syncer.SyncGroup) error {
			if transport != nil {
				return transport(ctx, group)
			}
			return nil
		}).Build(),
	} {
		t.Cleanup(func() { patch.UnPatch() })
	}
	registry, err := coordview.RecoverShardViewRegistryWithDataViews(t.Context(), catalog, &stubSyncer{}, refs)
	require.NoError(t, err)
	t.Cleanup(registry.Close)
	cfg := cfgFor(1, 10, []int64{1}, nil)
	cfg.Version = 10
	cache := newTestCache(cfg)
	cache.PublishLoadConfig(1, cfg, 10)
	cache.PublishDataView(1, removedShardData(latest))
	t.Cleanup(registry.RegisterPublicationListener(cache.PublishShard))
	cache.MarkReady()
	return registry, cache, NewDefaultBalancer(cache, registry, nil, nil)
}

func TestGAP04PeriodicReconcileRequiresCompletePublishedReplacement(t *testing.T) {
	for _, name := range []string{
		"not_published", "data_view_temporarily_unavailable", "previous_epoch", "publication_ahead_of_data_view",
		"publication_missing_member", "same_length_wrong_member", "publication_still_contains_source", "lineage_mismatch",
		"source_still_in_data_view", "matching_reordered_members", "new_physical_data_version",
	} {
		t.Run(name, func(t *testing.T) {
			old, latest, publication := removedShardViews()
			wantRemoved := false
			switch name {
			case "not_published":
				publication = nil
			case "data_view_temporarily_unavailable":
				latest = nil
			case "previous_epoch":
				publication.ShardSetEpoch = 2
			case "publication_ahead_of_data_view":
				publication.ShardSetEpoch = 4
			case "publication_missing_member":
				publication.Shards = publication.Shards[:1]
			case "same_length_wrong_member":
				publication.Shards[1].Vchannel = "other_1v3"
			case "publication_still_contains_source":
				publication.Shards = append(publication.Shards, old.Shards[0])
			case "lineage_mismatch":
				publication.Shards[0].Lineage = &viewpb.QueryViewLineage{Vchannels: []string{"child-a_1v3", "child-b_1v4"}, SwitchTimetick: 200}
			case "source_still_in_data_view":
				latest = old
				publication.ShardSetEpoch, publication.Shards = old.ShardSetEpoch, old.Shards
			case "matching_reordered_members":
				publication.Shards[0], publication.Shards[1] = publication.Shards[1], publication.Shards[0]
				wantRemoved = true
			case "new_physical_data_version":
				latest.DataVersion = &viewpb.DataVersion{StreamingVersion: 5, CompactVersion: 6}
				latest.Shards[0].Partitions[0].SegmentManifestVersions[0] = 7
				wantRemoved = true
			}
			registry, cache, controller := removedShardFixture(t, publication, nil, nil, nil)
			cache.PublishDataView(1, removedShardData(latest))
			source := cacheShard(1, 10)
			manager := registry.Ensure(source)
			for range 2 {
				controller.Trigger()
				_ = controller.Reconcile(t.Context()) // Allocation can wait for capacity / an unavailable DataView.
				if wantRemoved {
					require.Nil(t, registry.Get(source))
				} else {
					require.Same(t, manager, registry.Get(source), "uncertified absence must not release a resident shard")
				}
			}
		})
	}
}

func TestGAP04PeriodicReconcileDrainsRemovedSourceThroughDurableDeletion(t *testing.T) {
	for _, state := range []viewpb.QueryViewState{viewpb.QueryViewState_QueryViewStateUp, viewpb.QueryViewState_QueryViewStateDown} {
		t.Run(state.String(), func(t *testing.T) {
			old, latest, publication := removedShardViews()
			source := cacheShard(1, 10)
			view := qviews.NewQueryViewAtCoordBuilder(10, old, source.VChannel).
				SetLoadInfoVersion(10).SetSchemaVersion(1).SetAssignments(map[int64]map[int64][]int64{1: {1: {1000}}}).Build()
			view.Meta.State = state
			// Persisted g2 with a retained source Up/Down is a crash window: the
			// publication is durable before preemption and teardown finish.
			recovered := []*viewpb.QueryViewOfShard{view}
			for _, shard := range latest.Shards {
				builder := qviews.NewQueryViewAtCoordBuilder(10, latest, shard.Vchannel).SetLoadInfoVersion(10).SetSchemaVersion(1)
				if shard.Vchannel == removedShardTarget1 {
					builder.SetAssignments(map[int64]map[int64][]int64{1: {1: {1000}}})
				}
				target := builder.Build()
				target.Meta.State = viewpb.QueryViewState_QueryViewStateUp
				recovered = append(recovered, target)
			}
			down := make(chan syncer.SyncView, 8)
			deleting, allowDelete := make(chan struct{}), make(chan struct{})
			var deleteOnce, allowOnce sync.Once
			allow := func() { allowOnce.Do(func() { close(allowDelete) }) }
			defer allow()
			transport := func(_ context.Context, group syncer.SyncGroup) error {
				for _, views := range group.ViewsByNode {
					for _, syncView := range views {
						response := syncView.View.IntoProto()
						if response.GetMeta().GetVchannel() == source.VChannel && response.GetMeta().GetState() == viewpb.QueryViewState_QueryViewStateDown {
							down <- syncView // An executing worker has not confirmed Down yet.
							continue
						}
						if response.GetMeta().GetState() == viewpb.QueryViewState_QueryViewStatePreparing {
							response.Meta.State = viewpb.QueryViewState_QueryViewStateReady
						}
						syncView.OnSyncResponse(qviews.NewQueryViewAtWorkNodeFromProto(response))
					}
				}
				return nil
			}
			save := func(ctx context.Context, views []*viewpb.QueryViewOfShard) error {
				for _, saved := range views {
					if saved.GetMeta().GetVchannel() == source.VChannel && saved.GetMeta().GetState() == viewpb.QueryViewState_QueryViewStateDropped {
						deleteOnce.Do(func() { close(deleting) })
						select {
						case <-allowDelete:
						case <-ctx.Done():
							return ctx.Err()
						}
					}
				}
				return nil
			}
			registry, _, controller := removedShardFixture(t, publication, recovered, transport, save)
			var removals atomic.Int32
			stop := registry.RegisterShardRemovalListener(1, func() { removals.Add(1) })
			defer stop()
			controller.Trigger()
			_ = controller.Reconcile(t.Context())
			var pending syncer.SyncView
			select {
			case pending = <-down:
			case <-time.After(5 * time.Second):
				t.Fatal("periodic reconcile did not request Down for the removed source")
			}
			require.NotNil(t, registry.Get(source), "worker confirmation is still outstanding")
			require.Zero(t, removals.Load())
			if state == viewpb.QueryViewState_QueryViewStateUp {
				require.True(t, pending.View.IntoProto().GetMeta().GetControl().GetPreemptServingLease())
			}
			response := pending.View.IntoProto()
			response.Meta.State = viewpb.QueryViewState_QueryViewStateDown
			pending.OnSyncResponse(qviews.NewQueryViewAtWorkNodeFromProto(response))
			select {
			case <-deleting:
			case <-time.After(5 * time.Second):
				t.Fatal("source teardown did not reach the final durable deletion")
			}
			require.NotNil(t, registry.Get(source), "node acknowledgments alone must not remove the manager")
			require.Contains(t, registry.CollectionShards(1), source)
			require.Zero(t, removals.Load())
			allow()
			require.Eventually(t, func() bool { return registry.Get(source) == nil }, 5*time.Second, time.Millisecond)
			require.NotContains(t, registry.CollectionShards(1), source)
			require.NotContains(t, registry.NodeShards(1), source)
			require.NotContains(t, registry.Snapshot().StatsMap(), source)
			require.EqualValues(t, 1, removals.Load())
			controller.Trigger()
			_ = controller.Reconcile(t.Context())
			require.Nil(t, registry.Get(source), "a later periodic pass must not recreate the removed source")
		})
	}
}

func TestGAP04PlanningRefreshDoesNotReuseProofForNewRemoval(t *testing.T) {
	_, latest, publication := removedShardViews()
	registry, cache, _ := removedShardFixture(t, publication, nil, nil, nil)
	source := cacheShard(1, 10)
	nextSource := qviews.ShardID{ReplicaID: 10, VChannel: removedShardTarget2}
	registry.Ensure(source)
	retained := registry.Ensure(nextSource)
	next := proto.Clone(latest).(*viewpb.DataViewOfCollection)
	next.ShardSetEpoch = 4
	next.Shards = []*viewpb.DataViewOfShard{next.Shards[0], {Vchannel: "child-a_1v3"}, {Vchannel: "child-b_1v4"}}
	policy := NewDefaultBalancePolicy()
	var refreshed bool
	controller := NewDefaultBalancer(cache, registry, balancePolicyFunc(func(reader balancercache.Reader, dirty []qviews.ShardID) *BalancePlan {
		// Reproduce a newer DataView arriving after the controller captures
		// publication evidence but before layout refreshes its input snapshot.
		// The real policy and apply/release paths still process the batch.
		cache.PublishDataView(1, removedShardData(next))
		reader.(*planningContext).refreshTargetInputs()
		refreshed = true
		return policy.Plan(reader, dirty)
	}), nil)
	controller.Trigger()
	_ = controller.Reconcile(t.Context())
	require.True(t, refreshed)
	require.Nil(t, registry.Get(source), "the originally certified source removal remains valid")
	require.Same(t, retained, registry.Get(nextSource), "new un-published membership must not inherit another shard's removal proof")
}

func TestGAP04RemovalCheckUsesDirtyShardLookups(t *testing.T) {
	_, _, publication := removedShardViews()
	registry, cache, _ := removedShardFixture(t, publication, nil, nil, nil)
	source := cacheShard(1, 10)
	target := qviews.ShardID{ReplicaID: 10, VChannel: removedShardTarget1}
	registry.Ensure(source)
	registry.Ensure(target)

	// Count actual resident visits rather than relying on a timing threshold.
	// One progress callback must not scan the collection's entire shard set.
	var rangeShards func(*balancercache.CollectionEntry, func(*balancercache.ShardEntry) bool)
	visits := 0
	patch := mockey.Mock((*balancercache.CollectionEntry).RangeShards).Origin(&rangeShards).
		To(func(c *balancercache.CollectionEntry, visit func(*balancercache.ShardEntry) bool) {
			rangeShards(c, func(shard *balancercache.ShardEntry) bool {
				visits++
				return visit(shard)
			})
		}).Build()
	defer patch.UnPatch()
	p := newPlanningContext(cache)
	p.captureRemovedShards(registry, []qviews.ShardID{target})
	require.Zero(t, visits, "a present dirty shard needs only its indexed DataView lookup")
	require.NotNil(t, p.ConfigForShard(source), "an unrelated removed shard is handled by its own event or the periodic scan")
	p.captureRemovedShards(registry, []qviews.ShardID{source, target})
	require.Zero(t, visits, "absent dirty shards also use keyed lookup without enumerating resident peers")
	require.Nil(t, p.ConfigForShard(source))
	require.NotNil(t, p.ConfigForShard(target))
}

// Membership publication already proves that this source can retire. A failed
// refresh for the collection's remaining shards must not keep its old manager.
func TestGAP04RemovedSourceReleaseDoesNotNeedSchemaRefresh(t *testing.T) {
	_, _, publication := removedShardViews()
	registry, _, controller := removedShardFixture(t, publication, nil, nil, nil)
	source := cacheShard(1, 10)
	registry.Ensure(source)
	var reads int
	controller.schemaVersion = func(context.Context, int64) (int32, error) {
		reads++
		return 0, merr.ErrServiceNotReady
	}
	controller.Trigger()
	require.ErrorIs(t, controller.Reconcile(t.Context()), merr.ErrServiceNotReady)
	require.Equal(t, 1, reads, "remaining shards share the failed collection metadata read")
	require.Nil(t, registry.Get(source), "proven removal does not depend on the next schema refresh")
}
