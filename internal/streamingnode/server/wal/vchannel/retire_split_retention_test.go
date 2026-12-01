package vchannel

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/moduleapi"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/walsummary"
	"github.com/milvus-io/milvus/pkg/v3/objectstorage"
	"github.com/milvus-io/milvus/pkg/v3/proto/streamingpb"
	"github.com/milvus-io/milvus/pkg/v3/util/nodescheduler"
)

func TestSplitRetirementReleasesSummaryDespiteLateDataViewRetention(t *testing.T) {
	for _, recovery := range []bool{false, true} {
		t.Run(map[bool]string{false: "live retirement", true: "recovered SPLITTED"}[recovery], func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			cm := storage.NewLocalChunkManager(objectstorage.RootPath(t.TempDir()))
			entered, resume := make(chan struct{}), make(chan struct{})
			var blockNext atomic.Bool
			fetch := func(ctx context.Context) (map[string]uint64, error) {
				if blockNext.Swap(false) {
					close(entered)
					select {
					case <-resume:
					case <-ctx.Done():
						return nil, ctx.Err()
					}
				}
				return map[string]uint64{splitSource: 5}, nil
			}
			openSummary := func(term int64) (*walsummary.Manager, *walsummary.Store, func()) {
				scheduler := nodescheduler.New(2)
				t.Cleanup(scheduler.Close)
				store := walsummary.NewStore(cm, "p0", term)
				return walsummary.NewManager(walsummary.ManagerConfig{
					PChannel: "p0", Term: term, Store: store,
					Runtime:           moduleapi.Runtime{Scheduler: scheduler},
					MaxRetentionBytes: 0, FetchDataViewRetention: fetch,
				}), store, scheduler.Close
			}
			openSource := func(summary *walsummary.Manager, meta *streamingpb.VChannelMeta) *PChannelRecoveryManager {
				manager, err := NewPChannelRecoveryManager(PChannelManagerConfig{
					PChannel: "p0", SummaryManager: summary,
					VChannelMetas: map[string]*streamingpb.VChannelMeta{splitSource: meta},
					Runtime:       moduleapi.Runtime{Scheduler: &recordingVChannelScheduler{}},
				})
				require.NoError(t, err)
				t.Cleanup(manager.Close)
				return manager
			}

			summary, store, stopSummary := openSummary(1)
			manager := openSource(summary, newSplitSourceMeta())
			var finalized bool
			observeSummaryDelete(t, summary, splitSource, 100, &finalized)
			require.True(t, finalized)
			summary.RequestFlushThrough(100)
			require.Eventually(t, func() bool { return summary.LastAcked() >= 100 }, 5*time.Second, time.Millisecond)
			observeOnManager(manager, newSplitShardCopy(splitSource, splitTaskID, 200))
			require.NoError(t, summary.GCOnce(ctx))
			require.Len(t, summary.Manifest().Chunks, 1, "a fenced source still protects retained Deletes until retirement")
			original := summary.Manifest().Chunks[0]
			originalKey := store.ChunkKey(original.Generation)

			var retired *streamingpb.VChannelMeta
			if recovery {
				observeOnManager(manager, retireSplitCopy(splitTaskID, 300, true))
				retired = vchannelMetaOf(t, manager, splitSource)
				for _, snapshot := range manager.ConsumeDirtySnapshots() {
					snapshot.MarkPersisted()
				}
				// Crash after the SPLITTED metadata save, before Summary GC. The
				// successor must recover release without replaying RetireSplit.
				manager.Close()
				stopSummary()
				summary, store, _ = openSummary(2)
				require.NoError(t, summary.Restore(ctx))
				summary.InitLastAcked(300)
				// Recovery rebuilds every module and its retention registration
				// before enabling GC. A stale Coord frontier must not undo this
				// recovered release even without another RetireSplit message.
				manager = openSource(summary, retired)
				require.Len(t, summary.Manifest().Chunks, 1)
			}

			// For a live source, retirement races with an in-flight Coord RPC.
			// For recovery, GC starts only after the module restored its release.
			// Both must ignore the stale frontier: a normal frontier would be
			// overwritten, while deleting the entry would leave a pinned zero.
			blockNext.Store(true)
			done := make(chan error, 1)
			go func() { done <- summary.GCOnce(ctx) }()
			select {
			case <-entered:
			case <-ctx.Done():
				t.Fatal("GC did not enter the retention RPC")
			}
			if !recovery {
				observeOnManager(manager, retireSplitCopy(splitTaskID, 300, true))
				retired = vchannelMetaOf(t, manager, splitSource)
			}
			close(resume)
			require.NoError(t, <-done)
			require.Empty(t, summary.Manifest().Chunks, "DroppedVChannelTimeTick must survive the stale Coord response")
			require.Eventually(t, func() bool { return summary.CanCleanupVChannel(splitSource, 100) }, 5*time.Second, time.Millisecond)
			require.Eventually(t, func() bool {
				exists, err := cm.Exist(ctx, originalKey)
				return err == nil && !exists
			}, 5*time.Second, time.Millisecond, "retired history must also leave object storage")
			manifest, exists, err := store.ReadManifest(ctx)
			require.NoError(t, err)
			require.True(t, exists)
			require.Empty(t, manifest.Chunks)
			require.Equal(t, uint64(100), manifest.TransformFastForwardTimeTick[splitSource])

			// Summary retirement never authorizes removal of the source's
			// replay filter or recreation of its write-path allocators.
			require.Equal(t, streamingpb.VChannelState_VCHANNEL_STATE_SPLITTED, retired.GetState())
			require.Equal(t, uint64(300), retired.GetCheckpointTimeTick())
			require.Equal(t, uint64(200), retired.GetSplitLineage().GetSwitchTimeTick())
			for _, snapshot := range manager.ConsumeDirtySnapshots() {
				snapshot.MarkPersisted()
			}
			require.Empty(t, manager.ConsumeCleanupSnapshots(moduleapi.CleanupContext{
				PhysicalTimeTick: 1000, SummaryRetired: summary.CanCleanupVChannel,
			}))
			require.NotNil(t, manager.Module(splitSource))
			require.False(t, manager.Module(splitSource).IsActive())
			state, ok := manager.RecoverySnapshot().VChannels[splitSource]
			require.True(t, ok, "the write-path fence must remain recoverable")
			require.Equal(t, splitTaskID, state.SplitTaskID)
			require.Empty(t, state.PartitionIDs)
			require.Nil(t, state.Schema)
			observeOnManager(manager, retireSplitCopy(splitTaskID, 350, true))
			observeOnManager(manager, newSplitShardCopy(splitSource, splitTaskID, 400))
			observeOnManager(manager, forwardedSplitSchema(5, 450))
			require.True(t, proto.Equal(retired, vchannelMetaOf(t, manager, splitSource)))
			require.Empty(t, manager.ConsumeDirtySnapshots())
		})
	}
}
