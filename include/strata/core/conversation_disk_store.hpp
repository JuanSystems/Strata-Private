// Disk-tier spill for parked conversations: when ConversationCache evicts an entry, this store
// writes the SavedConversation to a file (the same v1 session-file format SAVE uses), so the
// next turn restores it in ~1-2 s instead of re-processing 72K tokens (~210 s). The
// conversation never disappears while there is disk.
//
// Pure host code: no CUDA. Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; the engine links
// it into strata_engine when STRATA_SPILL is enabled (Phase 1b). A nullptr spill_ pointer in
// ConversationCache reproduces today's behavior exactly (no spill, conversation dropped on
// eviction) for A/B tests and regression safety.
#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_delta.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {

/// A manifest entry for a spilled conversation. Holds the cheap prefix-match data in RAM
/// (ids + imgs + geometry + layer carve + cvec flag); the heavy payload (K/V + running
/// state, ~1.4 GiB at 72K tokens) lives on disk until a request matches the prefix.
struct DiskEntry {
    uint64_t serial = 0;                              // unique, mirrors ConversationCache's serials_
    std::string path;                                  // <spill_dir>/conv-<serial>.bin
    // The prefix data the next turn's `best()` matches against: the entry's live ids plus
    // its checkpoint lengths (ckpt_ids and ckpt_lens below — a full write's .bin stores the
    // whole capture chain, so every length is a promise the file keeps).
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    // The deepest checkpoint's ids/imgs (the turn boundary — what the next request's prompt
    // actually matches, since the client re-renders the history without the assistant's
    // thinking tokens). When the live ids don't match the prompt (because of reasoning tokens
    // the client strips), best() falls back to matching against ckpt_ids.
    std::vector<int32_t> ckpt_ids;
    std::vector<ConversationImageKey> ckpt_imgs;
    // EVERY checkpoint length the entry's files can deliver as a resume point (the whole
    // capture chain for a bare .bin; spill_resume_checkpoints' set for a journal-folded
    // entry — the .rst carries exactly those). The deepest alone (ckpt_ids) is the
    // end-of-prompt checkpoint under --tail-role-token, which carries the reasoning-effort
    // tail turn the next prompt NEVER re-sends — so it is never a prefix of the next prompt
    // and best() cannot see past it. A checkpoint of length L is a prefix of the live ids (a
    // cut at position L), so the LENGTH plus the live's ids is enough to match it against a
    // prompt: L is a resume point when L < prompt.size() and L <= the live/prompt common
    // prefix (the images below L must align too). Populated everywhere ckpt_ids is.
    std::vector<uint32_t> ckpt_lens;
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    bool cvec = true;
    uint64_t file_bytes = 0;                           // for LRU byte-budget accounting
    uint64_t used = 0;                                 // LRU stamp (monotonic)
    // A shared-prefix snapshot (the pinned system prompt's K/V, written as pfx-<serial>.bin):
    // a cross-conversation asset, not a branch of one conversation. Set by put()/put_async()
    // (the caller says which kind this image is) and re-derived from the file name on reload.
    // The ids-based prefix_snapshot() predicate (live ids == the deepest checkpoint's ids)
    // still recognizes prefix-shaped files written by older builds under the conv- name, so
    // every protection keeps BOTH signals: e.prefix || prefix_snapshot(e).
    bool prefix = false;
    // ── Delta journal (STRATA_SPILL_JOURNAL=1) ── the .dlt appended beside the .bin: its
    // bytes (counted in file_bytes too) and its record count. A conversation on disk is the
    // PARENT .bin (written once, at the conversation's first park, never touched again) plus
    // its CHILDREN — the .dlt's append-only records, one per later park, each carrying only
    // the newest part of the conversation. take() reads the parent and applies every child
    // record in order; a park that finds this entry as its delta base appends one record
    // instead of rewriting the .bin. Nothing ever folds the records back into the parent:
    // the pair grows append-only for the conversation's whole life, and the disk budget's
    // LRU (not a rewrite) bounds the footprint.
    uint64_t journal_bytes = 0;
    uint32_t journal_records = 0;
    // ── Layer-split stages (conv-<serial>.stage<k>.bin) ── the count and each stage file's
    // layer carve, so find_delta_base can match a new capture's stage images against this
    // entry's: a record carries one section per image, and a stage count or carve mismatch
    // cannot chain. An entry whose stage files exist but whose carve lists are empty (a
    // pre-v4 .idx that has not been regenerated yet) is never used as a delta base — the
    // full write replaces it once and fills them in.
    uint32_t n_stages = 0;
    std::vector<int64_t> stage_layer_lo;
    std::vector<int64_t> stage_layer_hi;
};

/// Disk-tier spill store. RAM manifest + payload-on-disk. Take = remove: when a conversation
/// comes back from disk, its file is deleted (no orphan copies of what's already in RAM).
/// All operations are fail-soft: a full or corrupt disk degrades to today's behavior, never
/// worse.
///
/// Phase 2 (async writes): the request path CAPTURES the snapshot synchronously (the GPU→host
/// copy must happen before the next request rewrites the session) but the disk write — hundreds
/// of MiB on a slow disk, tens of seconds on Kaggle-class hardware — runs on a background
/// writer thread. Queue depth is 1 (plus the image in the writer's hands): each image is
/// hundreds of MiB of host RAM, and the back-to-back parks that overflow the queue are the
/// retry loop's earlier capture of the SAME conversation, superseded by the newer one anyway.
/// Readers (take/best/size/…) and the sync put() first DRAIN the queue via flush_pending(), so
/// after any public call returns, the manifest is exactly what is on disk and no two threads
/// touch entries_ — the writer only mutates it between flushes, while the main thread is
/// blocked inside flush_pending().
class ConversationDiskStore {
public:
    /// `dir` is created (with parents) if missing. `budget_bytes = 0` disables the store
    /// (put() returns false; best() returns no match). `identity = nullptr` skips the
    /// model/config fingerprint check on read (test fixture only).
    ConversationDiskStore(std::string dir, uint64_t budget_bytes,
                          const SessionFileIdentity* identity = nullptr);
    ~ConversationDiskStore();

    // The store is held by unique_ptr everywhere (make_disk_store); it is NOT movable since
    // Phase 2 — the background writer thread, its mutex and its condition_variable are
    // non-movable, and no call site ever moved the store by value.
    ConversationDiskStore(const ConversationDiskStore&) = delete;
    ConversationDiskStore& operator=(const ConversationDiskStore&) = delete;

    bool enabled() const { return budget_ != 0; }
    const std::string& dir() const { return dir_; }
    // STRATA_SPILL_DIAG=1 (the per-record breakdown, and the ranked manifest dump on every request).
    bool diag() const { return diag_; }

    // ---- Readers that do not wait for the writer (--conversation-spill-nowait, opt-in) ----
    // Off (the default): best(), holds() and disk_resume_for() drain the background writer first
    // and read the manifest, as before. On: while a write is queued or in flight they read the
    // manifest as it was when that write started PLUS every queued / in-flight image (each as the
    // entry it will become), so the next request does not wait for the previous turn's write.
    // take() and every mutator still drain first. STRATA_SPILL_NOWAIT=1 turns it on too.
    void set_nowait(bool on) { nowait_ = on; }
    bool nowait() const { return nowait_; }
    // What a nowait reader matches against: one manifest entry, or one image a write will land.
    struct EntryView {
        std::vector<int32_t> ids;
        std::vector<ConversationImageKey> imgs;
        std::vector<uint32_t> ckpt_lens;
        std::vector<int32_t> ckpt_ids;
        std::vector<ConversationImageKey> ckpt_imgs;
        bool cvec = true;
        bool prefix = false;
        uint64_t serial = 0;
    };
    // The entries a reader matches against right now (see set_nowait). The count of them, without
    // waiting: the summary line of restore_from_disk_or_ram.
    size_t views_size() const;
    // f(ids, imgs, ckpt_lens, ckpt_ids, ckpt_imgs, cvec, prefix, serial, index) over those entries,
    // oldest first; `index` is the manifest index when the writer is idle (else the view's position).
    template<class F> void visit_views(F&& f) const;

    // ---- Park path (the new evict_oldest calls this) ----
    // Writes `image` (captured in RAM by ConversationCache::take) to <dir>/conv-<serial>.bin
    // using session_file_write (atomic temp+rename+fsync). On a full disk or I/O error returns
    // false: the caller then drops the image as today (the spill only ever improves the
    // current state). `serial` is the cache's serial for this entry — the file name is
    // derived from it, so two parked conversations never collide.
    // Sync version: drains any in-flight background write first, then writes on the CALLING
    // thread. Tests and rare paths use this; the engine's park path uses put_async().
    // `prefix = true` marks the image as a shared-prefix snapshot (pinned system prompt K/V):
    // it is written as pfx-<serial>.bin, survives the same-conversation cleanups and the
    // reload dedupe, is never dropped in favor of a queued conversation image, and is NOT
    // consumed by take() (many conversations branch from it).
    bool put(SavedConversation&& image, uint64_t serial, const SessionFileIdentity& id,
             const SessionWriteOptions& options = {}, bool prefix = false);

    // ---- Async park path (the engine's park_current_body uses this) ----
    // Enqueues the image for the background writer and returns immediately (the request's
    // prompt read is not stalled by the disk write). Returns false only when the store is
    // disabled or the enqueue fails (caller logs and drops the image, as with sync put).
    // After a successful write the writer also runs the superseded cleanup (same-branch
    // older spills are deleted), so a retry loop does not pile up conv-<serial>.bin files.
    // `prefix = true`: a shared-prefix snapshot (see put()); the queue holds ONE conversation
    // image plus TWO prefix images (the shared head and a workspace's system-prompt end), and
    // a prefix is never dropped in favor of a conversation image (its loss is unrecoverable this run; a dropped conversation capture is usually
    // the superseded older capture of the same conversation anyway).
    bool put_async(SavedConversation&& image, uint64_t serial, const SessionFileIdentity& id,
                   const SessionWriteOptions& options = {}, bool prefix = false);

    // Wait until no background write is pending or in flight. After this returns, the
    // manifest reflects every put_async() the store has accepted. Const so best()/size()
    // can drain before reading entries_ (the queue members are mutable).
    void flush_pending() const;

    // ---- Skip-check for the park path ----
    // True when the disk already holds THIS conversation equal or longer (same branch, same
    // cvec, images lined up), so a new capture+write would add nothing. best() cannot express
    // this: conversation_prefix() is a STRICT-prefix match (n >= prompt.size() returns 0), so
    // an entry exactly the length of the conversation — the retry-loop case — never matches.
    // Also consults ckpt_ids: when the client strips the assistant's thinking tokens, the
    // entry's deepest checkpoint is what equals the conversation the next park would write.
    // Drains the writer first, like every reader.
    bool holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) const;

    // --conversation-spill-gain: the deepest resume point the disk can deliver for the LIVE
    // conversation `ids` — the longest promised length (the entry's ids, its deepest checkpoint,
    // every ckpt_lens cut) that is a strict prefix of `ids` with the images below it aligned,
    // over every entry with the same cvec (best_match_tokens with the live ids as the "prompt").
    // 0 when the disk holds nothing of it. Drains the writer first, like every reader.
    int64_t disk_resume_for(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                            bool cvec) const;

    // ---- Bytes written (the measuring instrument for disk writes between turns) ----
    // Every byte this store wrote since it was built, by file kind. A conversation's .bin and its
    // stage files count as bin/stage; a shared-prefix snapshot's (.bin + stages) as prefix; the
    // .dlt record, the .rst sidecar (each whole rewrite) and the .idx metadata on their own.
    // Atomic: the writer thread adds, any thread reads.
    // --conversation-spill-state-files (opt-in): every v3 append writes its sidecar as an index
    // of write-once state files (DeltaStateOptions::split) — a state the previous append already
    // wrote is not written again. STRATA_SPILL_STATE_FILES=1 turns it on too (read once, in the
    // constructor). Off: the inline .rst of today, byte for byte.
    void set_state_files(bool on) { state_files_ = on; }
    bool state_files() const { return state_files_; }
    // --conversation-spill-tail-capture: the kept prefix (tokens) a delta append of `probe` would
    // get right now — find_delta_base on an image without K/V (its ids, images, cvec, geometry,
    // layer carve and its stage images' carves are all it reads). 0: no base (capture it whole).
    // The capture then copies the K/V from there on only (SavedConversation::tail_from). Drains
    // the writer first (the base must be the one the next write sees).
    uint64_t delta_keep_for(const SavedConversation& probe) const;

    // The files the last successful take() read: its .bin, stage files, journal and state sidecar
    // (the entry's whole footprint) — the restore line's "MiB read".
    uint64_t last_take_bytes() const { return last_take_bytes_; }

    struct WriteCounters {
        uint64_t bin = 0, stage = 0, dlt = 0, rst = 0, idx = 0, prefix = 0;
        uint64_t total() const { return bin + stage + dlt + rst + idx + prefix; }
    };
    WriteCounters bytes_written() const;

    // ---- Shared-prefix snapshots ----
    // The token lengths of every prefix-kind entry in the manifest (drains the writer first,
    // like every reader). The engine asks once after reload_from_disk() and keeps the answer
    // as this run's "already on disk" set, so the first request of every new conversation can
    // skip re-capturing (GPU->host, tens of MiB) a prefix the disk already holds.
    std::vector<int64_t> prefix_pin_lengths() const;

    // ---- Restore path (the new conversations.best() falls back to this) ----
    // Same contract as ConversationCache::best(): the longest prefix among the manifest's
    // entries. O(manifest size) in RAM — does not touch the disk payload.
    // Templated on the prompt's token type, mirroring ConversationCache::best(): the engine
    // holds ids as std::vector<long> on Linux x86_64, and a fixed int32_t signature would force
    // a copy at the call site.
    template<class Token>
    ConversationCache::Match best(const std::vector<Token>& prompt,
                                   const std::vector<ConversationImageKey>& images, bool cvec) const;

    // Reads, validates (session_file_read's full check: header, identity, bounded parse, hash)
    // the entry's base .bin — and applies its delta journal on top (each record hash-checked
    // as its bytes stream in; a torn or unchainable tail truncates the journal at the last
    // good record, and a journal whose first record does not chain is dropped whole). The
    // entry STAYS in the manifest (its file too): that is what lets the next park of the same
    // conversation APPEND a delta to this base instead of rewriting the .bin, and what makes
    // holds() skip the re-capture of an unchanged conversation (the retry case). A
    // shared-prefix entry is not consumed either (many conversations branch from it).
    // nullopt: I/O error, corrupt file, identity mismatch, or RAM preflight refusal (the file
    // is kept on a RAM refusal so a later turn with more free RAM can retry — the entry is
    // then dropped from the manifest as before, since nothing about it is usable right now).
    // Phase 2: if the entry is still being written by the background thread, take() waits
    // (condvar) for the write to finish before reading.
    std::optional<SavedConversation> take(const ConversationCache::Match& m, const SessionFileIdentity& id,
                                          const SessionReadLimits& limits = {});

    // ---- Management ----
    size_t size() const {
        flush_pending();
        return entries_.size();
    }
    uint64_t bytes() const {
        flush_pending();
        return bytes_;
    }
    uint64_t budget() const { return budget_; }
    size_t writes() const { return writes_; }
    size_t restores() const { return restores_; }
    size_t drops() const { return drops_; }    // LRU evictions from the disk tier itself
    size_t lost() const { return lost_; }       // RAM-and-disk-both-refused count (logged)

    // LRU eviction of the disk tier itself: when put() would exceed budget_, the least
    // recently used entry is deleted. Returns false only when the manifest is empty (or every
    // candidate is pinned or protected). Called by put() internally — NO flush here (put() and
    // the writer already hold the single-thread invariant; flushing would deadlock the writer).
    // protect_serial: an append's own base never pays for its own record (its `used` stamp is
    // the newest anyway; the guard covers the only-entry case). UINT64_MAX: today's behaviour.
    bool evict_oldest(uint64_t protect_serial = UINT64_MAX);

    // #879 (non-finite logits poison): purge every spill file and clear the manifest.
    // Mirrors ConversationCache::clear() — the disk tier must not keep a poisoned conversation.
    size_t clear();

    // Phase 1: spill does not survive engine restarts. Called once at startup; deletes
    // every conv-*.bin in dir_ and any leftover .tmp files. Phase 3 will replace this with a
    // sidecar .idx scan to keep spills across restarts.
    void purge_on_startup();

    // Reload every valid spill file from disk on engine startup, so a request can restore a
    // conversation the previous engine run spilled. Scans the spill dir for conv-*.bin files,
    // validates each with session_file_read (header + identity + payload hash + full parse),
    // captures the cheap manifest data (ids, imgs, geometry, layer carve, cvec, file_bytes) and
    // DROPS the heavy K/V from RAM right after.
    //
    // The disk budget is enforced by evict_oldest() (the real LRU): files that don't fit are
    // deleted with proper accounting (drops_++). The spill dir can hold conversations from
    // multiple sessions, so we no longer assume the highest serial "includes" the others —
    // every valid file is loaded and the LRU decides what stays.
    //
    // Files that fail validation (corruption, identity mismatch, unsupported version) are
    // deleted: they can never match this engine. A SessionError::memory (RAM preflight refused)
    // KEEPS the file — the next engine start with more free RAM may succeed. A std::bad_alloc
    // mid-read stops the loop: the remaining files stay on disk for a later reload (NOT deleted
    // — they were never validated, and deleting unvalidated files was the bug).
    //
    // Iteration order: ASCENDING by serial (oldest first), so entries_ ends up oldest-first
    // (LRU front = oldest), matching put()'s order. Under budget pressure, evict_oldest()
    // pops the OLDEST spill (the right one) — never the newest.
    //
    // Leftover .tmp files (an interrupted write) are cleaned. Returns the count of files that
    // were read and pushed into the manifest (NOT the count of survivors — see size()).
    size_t reload_from_disk(const SessionFileIdentity& identity);

    // The same drop_superseded contract as ConversationCache's: when a fresh park supersedes
    // an old branch (same deepest checkpoint), the old spill file is deleted. Called by the
    // engine after ConversationCache::drop_superseded.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                            const std::vector<ConversationCheckpoint>& checkpoints, bool cvec);

    // ── Manifest inspection (for diagnostics) ──
    // Returns a pointer to entry i's ids, or nullptr if i is out of range. Used by the
    // restore_from_disk_or_ram diagnostic log to show what the manifest holds vs the prompt.
    const std::vector<int32_t>* entry_ids(size_t i) const {
        return i < entries_.size() ? &entries_[i].ids : nullptr;
    }
    const std::vector<ConversationImageKey>* entry_imgs(size_t i) const {
        return i < entries_.size() ? &entries_[i].imgs : nullptr;
    }
    // The entry's checkpoint lengths (every resume point the files can deliver) — used by the
    // restore_from_disk_or_ram diagnostic to show what best() could match against.
    const std::vector<uint32_t>* entry_ckpt_lens(size_t i) const {
        return i < entries_.size() ? &entries_[i].ckpt_lens : nullptr;
    }
    uint64_t entry_serial(size_t i) const {
        return i < serials_.size() ? serials_[i] : 0;
    }

private:
    std::string dir_;
    uint64_t budget_ = 0;
    uint64_t bytes_ = 0;
    uint64_t next_used_ = 1;        // LRU stamp
    size_t writes_ = 0, restores_ = 0, drops_ = 0, lost_ = 0;
    SessionFileIdentity identity_;  // when bound, written files carry this; reads must match
    bool identity_bound_ = false;
    std::deque<DiskEntry> entries_;   // oldest-first (LRU)
    std::deque<uint64_t> serials_;   // entries_[i]'s serial, mirrors ConversationCache

    // ── Background writer (Phase 2) ── queue + one thread. The queue holds at most 2 images;
    // every public reader drains it first (flush_pending), so entries_ is single-threaded.
    struct PendingWrite {
        SavedConversation image;
        uint64_t serial = 0;
        SessionFileIdentity id;
        SessionWriteOptions options;
        bool prefix = false;   // a shared-prefix snapshot: queue-priority and never dropped for a conversation
        // Cheap copies for the post-write superseded cleanup (the checkpoints are NOT copied:
        // they hold K/V; the cleanup's prefix branch only needs ids/imgs/cvec).
        std::vector<int32_t> sup_ids;
        std::vector<ConversationImageKey> sup_imgs;
        bool sup_cvec = true;
        EntryView view;   // nowait readers: the entry this write will land as (filled when nowait_)
    };
    bool nowait_ = false;                         // set_nowait()
    std::vector<EntryView> busy_views_;           // nowait: the manifest + the in-flight image, at the pop
    static EntryView view_of(const SavedConversation& image, bool prefix, uint64_t serial);
    mutable std::mutex writer_mu_;
    mutable std::condition_variable writer_cv_;   // writer waits for work; flush waits for idle
    std::thread writer_;
    bool writer_stop_ = false;                    // set by the destructor
    bool writer_busy_ = false;                    // writer moved an image out and is writing it
    std::deque<PendingWrite> pending_;
    size_t async_dropped_ = 0;                    // queue-overflowed images (logged)
    // bytes_written()'s counters (write_idx is const, hence mutable)
    mutable std::atomic<uint64_t> w_bin_{0}, w_stage_{0}, w_dlt_{0}, w_rst_{0}, w_idx_{0}, w_prefix_{0};
    // One line after each background write: what it wrote, by kind, and the run's total.
    void log_written(const WriteCounters& before) const;
    // The .rst breakdown (conversation_delta_state_describe) goes out once per run, and after
    // every append under STRATA_SPILL_DIAG=1. Writer-thread only.
    bool said_state_sizes_ = false;
    bool state_files_ = false;   // set_state_files()
    uint64_t last_take_bytes_ = 0;   // last_take_bytes()
    // ── Delta journal (read once in the constructor): DEFAULT ON since the v2 multi-image
    // record — a park that finds a delta base appends a conv-<serial>.dlt record instead of
    // rewriting the .bin and its stage files. STRATA_SPILL_JOURNAL=0 opts out (the A/B escape
    // for the pre-journal on-disk shape); the constructor decides, this default only matters
    // before it runs.
    bool journal_ = true;
    // ── v3 journal records (read once in the constructor, DEFAULT ON): the record carries only
    // the tables and the new K/V, and the running state + checkpoint of every image live in ONE
    // sidecar, conv-<serial>.rst, replaced atomically by every append — the record stops being
    // O(model state) per turn and the writer's O(state) front-buffer peak disappears.
    // STRATA_SPILL_JOURNAL_V3=0 writes v2 records (the escape hatch; the .rst of an entry it
    // appends to is removed, and the fold falls back to the state inside the records).
    bool journal_v3_ = true;
    // ── Per-record diagnostics (read once in the constructor): STRATA_SPILL_DIAG=1 logs the
    // [delta/diag] line after every successful plan — where the record's bytes are (live state,
    // checkpoint, K/V sent vs expected). The Phase 0 instrument; off by default.
    bool diag_ = false;
    // Fresh-serial source for the put() collision guard: reloaded spills keep the serials of
    // the runs that wrote them, while the RAM cache's park counter restarts at 1 every engine
    // start — a colliding park must not replace a DIFFERENT conversation's files. Lifted above
    // every serial seen at reload, and above every serial written since.
    uint64_t next_fresh_serial_ = 1;

    // ── Append-only by design: there is NO compaction. The old triggers (64 MiB / 20% of the
    // .bin / 16 records) and the compact_journal/compact_idle/compact_all trio that folded a
    // journal back into its .bin are removed on purpose — a fold re-reads and REWRITES the
    // whole history (.bin + stage files), which is exactly the write amplification the
    // parent/children design exists to eliminate. The journal grows for the conversation's
    // whole life; the disk budget's LRU (evict_oldest — whole entries only, never a rewrite)
    // keeps the footprint inside budget_.

    void writer_loop();
    // The sync put()'s body, shared by put() and the writer thread. NO locking inside.
    // A prefix=true write whose exact prefix (ids + images + cvec) is already held SUCCEEDS
    // as a no-op (returns true, nothing written): a restart's first request must not write a
    // duplicate pfx-<serial>.bin of what a previous run left on disk.
    bool put_impl(SavedConversation&& image, uint64_t serial, const SessionFileIdentity& id,
                  const SessionWriteOptions& options, bool prefix);
    // drop_superseded()'s body, shared by the public wrapper and the writer thread.
    // protect_serial: the delta base the writer just appended to — the exact-match, prefix and
    // re-render branches all describe "this conversation's older spill", and after an append
    // the base entry IS the newest state of that conversation, so without the guard the very
    // cleanup that follows every write would delete it (with .bin and .dlt) one step after the
    // append. UINT64_MAX (the default) protects nothing: today's behaviour.
    size_t drop_superseded_impl(const std::vector<int32_t>& ids,
                                const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                uint64_t protect_serial = UINT64_MAX);
    // Post-reload cleanup: same-conversation duplicates left by earlier runs (one serial per
    // park, none of them superseded because the client re-renders the assistant thinking).
    // The newest serial of each conversation wins; the older files are deleted. Called at
    // the end of reload_from_disk(), so the FIRST start after this fix collapses the
    // accumulated duplicates (measured: 18 files for 1 conversation) back to one set.
    size_t dedupe_loaded();
    // Post-write cleanup the writer runs: same-branch older spills go (prefix of the new live).
    // protect_serial forwards to drop_superseded_impl (the delta base survives its own append).
    size_t drop_superseded_light(const std::vector<int32_t>& ids,
                                 const std::vector<ConversationImageKey>& images, bool cvec,
                                 uint64_t protect_serial = UINT64_MAX) {
        return drop_superseded_impl(ids, images, {}, cvec, protect_serial);
    }
    // ── Delta journal: the writer-side selection and append ──
    // The manifest entry a new image can extend by a delta: same cvec, geometry and layer
    // carve (a layer split's stage count and every stage's carve must line up with the
    // capture's), not a shared prefix, and holding a prefix of the image's live ids. Three
    // cuts count:
    //   1. the entry's own ids — the conversation grew on top of the spill;
    //   2. its deepest checkpoint's — the client re-rendered the history and that turn
    //      boundary survives verbatim inside the new render;
    //   3. the LONGEST COMMON PREFIX with either list, when a pinned shared root is on disk
    //      (pin_len > 0), the cut falls strictly past that root, covers at least half the new
    //      image, and sits at the old render's frontier (same_lineage: within a slack of the
    //      old entry's deepest checkpoint, or its ids end when it saved no checkpoint) — the
    //      measured shape of a same-conversation re-render, whose divergence lands BELOW the
    //      old checkpoint where neither exact cut can see it. Without a pinned root on disk
    //      the conservative exact cuts above are the only path.
    // The candidate keeping the most tokens wins; the base must carry at least half the new
    // image (the codec's own rule) or the record would not save a rewrite.
    struct DeltaBase {
        size_t index = 0;
        uint64_t keep_tokens = 0;
    };
    std::optional<DeltaBase> find_delta_base(const SavedConversation& image) const;
    // Append one record for `image` to base's journal, update the entry (ids, imgs, ckpt,
    // file_bytes, journal accounting) and refresh the .idx. Any anomaly (the file's size does
    // not match the entry's journal_bytes, a plan the codec refuses, an I/O failure) returns
    // false with nothing landed in the manifest — the caller falls back to the full write,
    // whose superseded cleanup then replaces this entry wholesale.
    bool append_delta(size_t base_index, uint64_t keep_tokens, const SavedConversation& image,
                      const SessionFileIdentity& id);

    // <dir>/conv-<serial>.bin — a whole conversation. `prefix`: <dir>/pfx-<serial>.bin — a
    // shared-prefix snapshot (the pinned system prompt's K/V). One serial space (the cache's
    // low half, the direct spills' high half): the name prefix tells the kinds apart.
    std::string path_for(uint64_t serial, bool prefix = false) const;
    // <dir>/conv-<serial>.dlt — a conversation's delta journal (never a prefix snapshot's).
    std::string path_for_dlt(uint64_t serial, bool prefix = false) const;
    // <dir>/conv-<serial>.rst — the v3 journal's state sidecar: the live running state and
    // the checkpoint of every image (main + stages) of the LAST appended record, replaced
    // atomically (temp + rename) by every append. Only conversations keep one (a prefix
    // snapshot is never a delta base), so the kind is fixed here.
    std::string path_for_rst(uint64_t serial) const;
    // The .rst's on-disk size (0 when absent; a stat error reads as 0, never throws) — the
    // budget accounting needs it before and after an append, whose net cost is the difference.
    uint64_t rst_file_bytes(uint64_t serial) const;
    // A layer split's spill: one extra self-contained session file per later stage
    // (conv-<serial>.stage<k>.bin; a shared-prefix snapshot's is pfx-<serial>.stage<k>.bin),
    // written by put() BEFORE the main .bin (the main is the commit point of the put) and
    // read back by take() right after the main image. The .idx sidecar does not describe
    // them; a stage file's bytes count toward DiskEntry::file_bytes.
    std::string path_for_stage(uint64_t serial, size_t k, bool prefix = false) const;
    // Total size of serial's stage files on disk (0 when the spill has none; a stat error
    // ends the sum, never throws). reload_from_disk's slow path adds this to the entry's
    // file_bytes: the .bin parse covers the main image only, and the .idx (when fresh)
    // already carries the put-time total, which includes the stage files.
    uint64_t stage_files_bytes(uint64_t serial, bool prefix = false) const;
    // Sidecar .idx: <dir>/conv-<serial>.idx (or pfx-<serial>.idx for a prefix snapshot) —
    // small manifest metadata without parsing the .bin.
    std::string path_for_idx(uint64_t serial, bool prefix = false) const;
    // Write the .idx atomically (temp + rename). Best-effort: on failure returns false, the
    // .bin is still valid and the next start falls back to a full parse of it.
    bool write_idx(const DiskEntry& e, const std::string& bin_path, const SessionFileIdentity& id) const;
    // Read and validate the .idx. Returns false on any I/O/parse/checksum/identity/freshness
    // error — never throws, never asserts. On success, fills `out` with the manifest data
    // (path set to the .bin). The caller sets serial, used, and pushes into the manifest.
    bool read_idx(const std::string& idx_path, DiskEntry& out, const SessionFileIdentity& id) const;
    // Remove a spill's .bin and its .idx (and the .idx.tmp) — best-effort, all three with
    // std::error_code. Used by every site that today does fs::remove(.bin).
    void remove_spill_files(const std::string& bin_path);
    void erase(size_t index);
    DiskEntry* find_by_serial(uint64_t serial);
    const DiskEntry* find_by_serial(uint64_t serial) const;
};

// ── Free-function helpers (testable without GPU/runtime) ─────────────────────────────────
// These wrap the integration points the engine calls: they take simple types (the cache, the
// store, plain id lists) so a test can exercise the cache+disk cooperation without loading any
// model. The engine's generate.cpp calls these (one or two lines per integration point), and
// the bulk of the spill logic is testable in src/core/conversation_spill_integration_test.cpp.

/// Configuration for the disk-tier spill store. Mirrors the engine's Options fields; passed
/// as a plain struct so the test does not depend on the engine's Options type.
struct SpillConfig {
    std::string path;            // empty: use data_dir/strata-spill/
    uint64_t budget_gib = 0;     // 0: disabled (today's behavior, A/B safe)
    int64_t min_tokens = 0;      // 0: inherit conversation-cache-min-tokens
    std::string data_dir;         // the model's data dir, used when path is empty
};

/// Build a ConversationDiskStore from SpillConfig + identity. Returns a disabled store
/// (budget = 0) when config.budget_gib == 0, so the engine's "if (disk_store.enabled())"
/// guards skip the spill path with zero overhead. The directory is created if missing.
/// The identity pointer is stored (non-owning); pass nullptr for tests that don't bind it.
std::unique_ptr<ConversationDiskStore> make_disk_store(const SpillConfig& cfg,
                                                        const SessionFileIdentity* identity);

/// Bind a disk store to a conversation cache (the engine's startup wiring, punta 1).
/// After this, every ConversationCache::evict_oldest() writes the evicted entry to disk
/// instead of dropping it. No-op when store is nullptr or disabled.
void attach_spill(ConversationCache& cache, ConversationDiskStore* store,
                  const SessionFileIdentity* identity);

/// Restore-path fallback (puntas 3+4): consult the disk store for a match deeper than every
/// RAM source — the live session's resume, a batch slot's tokens, and the RAM cache's own parked
/// match (parked.tokens; the stale-fork fix: an abandoned branch sitting in the cache must not
/// shadow the same conversation's newer state on disk). If the disk has a deeper match, take
/// it. Returns the restored image (or nullopt on miss / I/O error / RAM refusal). The caller
/// (engine) then runs the existing conversation_snapshot_validate / restore path on the image,
/// unchanged. The image's K/V is fully materialized in host RAM by this call.
///
/// `parked` is the RAM cache's best() result; `disk` is the spill store (may be nullptr or
/// disabled — returns nullopt in that case). `limits` carries the engine's RAM preflight.
/// Templated on the prompt's token type to mirror ConversationCache::best(): the engine holds
/// ids as std::vector<long> on Linux x86_64.
template<class Token>
std::optional<SavedConversation> restore_from_disk_or_ram(
    const ConversationCache::Match& parked, const ConversationDiskStore* disk,
    const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
    int64_t resume, int64_t slot_tokens, const SessionFileIdentity& identity,
    const SessionReadLimits& limits = {});

/// Drop superseded entries from the disk store (punta 5). Mirrors ConversationCache::
/// drop_superseded — when a fresh park supersedes an old branch (same deepest checkpoint),
/// the old spill file is deleted. No-op when disk is nullptr or disabled. Returns the count
/// dropped. Kept as a free function so the engine can call it after the cache's drop_superseded
/// with the same arguments, and tests can exercise it directly.
size_t spill_drop_superseded(ConversationDiskStore* disk,
                             const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                             const std::vector<ConversationCheckpoint>& checkpoints, bool cvec);

/// Clear the disk store (punta 6, the #879 non-finite poison case). Mirrors ConversationCache::
/// clear — after NaN logits, every parked conversation (RAM and disk) goes. No-op when disk is
/// nullptr. Returns the count of disk entries removed.
size_t spill_clear(ConversationDiskStore* disk);

/// Purge the spill directory at engine startup (punta 7). Phase 1: spills do not survive
/// restarts; this deletes every conv-*.bin and leftover .tmp from a prior interrupted write.
/// No-op when disk is nullptr.
void spill_purge_on_startup(ConversationDiskStore* disk);

/// Reload the spill manifest from disk at engine startup. Validates and loads EVERY valid
/// conv-*.bin in the spill dir; the disk budget is enforced by evict_oldest() (the real LRU),
/// so files that don't fit are deleted with proper accounting (drops_++). The spill dir can
/// hold conversations from multiple sessions — we no longer assume the highest serial
/// "includes" the others.
///
/// Called after attach_spill binds the engine's SessionFileIdentity. Files that fail
/// validation (corruption, identity mismatch) are deleted; SessionError::memory keeps the
/// file for a later start with more free RAM; a std::bad_alloc mid-read stops the loop and
/// leaves the remaining files on disk (NOT deleted — they were never validated). No-op when
/// disk is nullptr. Returns the count of files that were read and pushed (NOT the survivors —
/// see ConversationDiskStore::size()).
size_t spill_reload_from_disk(ConversationDiskStore* disk, const SessionFileIdentity& identity);

// ── Template implementations ──────────────────────────────────────────────────────────────
// Templates cannot live in conversation_disk_store.cpp; their definitions must be visible at
// the call site (the engine instantiates them with std::vector<long>, the tests with
// std::vector<int32_t>). Both delegate to non-template helpers in the .cpp that take
// std::vector<int32_t> after a cheap conversion, so the disk payload stays in the .cpp.

namespace detail {

// Non-template helper used by the template best(): matches the manifest entry against the
// prompt — the live ids as a strict prefix (conversation_prefix), the deepest checkpoint the
// same way, AND every checkpoint length in `ckpt_lens` (a checkpoint of length L is a prefix
// of the live ids, so it matches the prompt up to min(L, common_prefix(live, prompt)); the
// images below L must align). Defined in conversation_disk_store.cpp.
int64_t best_match_tokens(const std::vector<int32_t>& entry_ids,
                          const std::vector<ConversationImageKey>& entry_imgs,
                          const std::vector<uint32_t>& ckpt_lens,
                          const std::vector<int32_t>& ckpt_ids,
                          const std::vector<ConversationImageKey>& ckpt_imgs,
                          const std::vector<int32_t>& prompt,
                          const std::vector<ConversationImageKey>& prompt_imgs);

} // namespace detail

template<class Token>
ConversationCache::Match ConversationDiskStore::best(const std::vector<Token>& prompt,
                                                     const std::vector<ConversationImageKey>& images,
                                                     bool cvec) const {
    ConversationCache::Match best;
    if (!enabled() || prompt.empty()) return best;
    // Convert the prompt to int32_t once: the engine holds ids as `long` on Linux x86_64, but
    // tokens are always <= INT32_MAX (a 32-bit model vocab fits in int32_t). The conversion is
    // a single pass and avoids forcing the caller to copy.
    std::vector<int32_t> prompt32;
    prompt32.reserve(prompt.size());
    for (const auto& t : prompt) prompt32.push_back(static_cast<int32_t>(t));
    // visit_views drains the writer first (a queued spill is invisible until it lands) unless
    // the nowait readers are on, then it also offers the queued / in-flight images. Oldest
    // first with `>=`: among equal matches the newest wins, as the old newest-first `>` did.
    visit_views([&](const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                    const std::vector<uint32_t>& lens, const std::vector<int32_t>& cids,
                    const std::vector<ConversationImageKey>& cimgs, bool e_cvec, bool /*prefix*/,
                    uint64_t serial, size_t i) {
        if (e_cvec != cvec) return;
        // best_match_tokens considers, in order: the live ids (a strict prefix — the plain
        // growth case), the deepest checkpoint's own ids, and EVERY checkpoint length in
        // ckpt_lens. The deepest alone is the end-of-prompt checkpoint under
        // --tail-role-token (it carries the effort-tail turn the next prompt does NOT
        // re-send — never a prefix); ckpt_lens lets best() see past it to the turn boundaries
        // the client's re-render still contains.
        const int64_t n = detail::best_match_tokens(ids, imgs, lens, cids, cimgs, prompt32, images);
        if (n > 0 && n >= best.tokens) {
            best.tokens = n;
            best.serial = serial;
            best.index = i;
            best.live = true;
        }
    });
    return best;
}

template<class F>
void ConversationDiskStore::visit_views(F&& f) const {
    auto entries = [&] {
        for (size_t i = 0; i < entries_.size(); ++i) {
            const DiskEntry& e = entries_[i];
            f(e.ids, e.imgs, e.ckpt_lens, e.ckpt_ids, e.ckpt_imgs, e.cvec, e.prefix, e.serial, i);
        }
    };
    if (!nowait_) {
        flush_pending();
        entries();
        return;
    }
    std::lock_guard<std::mutex> lk(writer_mu_);
    if (!writer_busy_) {
        // no write in flight: the manifest is stable (only the caller's own thread mutates it, after
        // a drain) — read it, then the queued images the writer has not taken yet
        entries();
        size_t i = entries_.size();
        for (const PendingWrite& p : pending_)
            f(p.view.ids, p.view.imgs, p.view.ckpt_lens, p.view.ckpt_ids, p.view.ckpt_imgs, p.view.cvec,
              p.view.prefix, p.view.serial, i++);
        return;
    }
    // a write in flight mutates the manifest: its state when that write started, plus that image
    size_t i = 0;
    for (const EntryView& v : busy_views_)
        f(v.ids, v.imgs, v.ckpt_lens, v.ckpt_ids, v.ckpt_imgs, v.cvec, v.prefix, v.serial, i++);
    for (const PendingWrite& p : pending_)
        f(p.view.ids, p.view.imgs, p.view.ckpt_lens, p.view.ckpt_ids, p.view.ckpt_imgs, p.view.cvec,
          p.view.prefix, p.view.serial, i++);
}

template<class Token>
std::optional<SavedConversation> restore_from_disk_or_ram(
    const ConversationCache::Match& parked, const ConversationDiskStore* disk,
    const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
    int64_t resume, int64_t slot_tokens, const SessionFileIdentity& identity,
    const SessionReadLimits& limits) {
    const int64_t ram_floor = std::max<int64_t>({resume, slot_tokens, parked.tokens});
    if (disk == nullptr || !disk->enabled()) return std::nullopt;
    // Convert prompt to int32_t for the disk store's best() (which iterates the manifest in RAM).
    std::vector<int32_t> prompt32;
    prompt32.reserve(prompt.size());
    for (const auto& t : prompt) prompt32.push_back(static_cast<int32_t>(t));
    auto disk_match = const_cast<ConversationDiskStore*>(disk)->best(prompt32, images, cvec);
    // ── DIAGNOSTIC: when the disk cannot beat the RAM floor, say WHICH of the three cases it is:
    // (a) "no usable disk match" — no entry matches the prompt at all (best() == 0: the manifest
    //     ids do not line up with the prompt anywhere), or
    // (b) "disk not better than live resume" — the disk HAS a match but the live session is at
    //     least as deep (disk_best <= max(resume, slot_tokens)): the NORMAL case for an in-process
    //     request that already holds the conversation; nothing is wrong and no alarm is needed, or
    // (c) "disk not better than the RAM-parked match" — the cache's parked entry is the winner.
    //     The stale-fork case: the cache holds a conversation's own abandoned branch while the
    //     disk holds its newer state, and the prompt's divergence sits below the branch's deepest
    //     checkpoint. The ranked dump below then shows exactly WHERE the prompt diverges from the
    //     disk's entries — the line the 2026-11-07 stop+comment log lacked (the old code returned
    //     before this diagnostic whenever the RAM cache had ANY match, so a low resume after a
    //     stop was inexplicable from the log alone).
    if (disk_match.tokens <= ram_floor) {
        const bool parked_wins = parked.tokens > std::max<int64_t>(resume, slot_tokens);
        const char* why = disk_match.tokens > 0
                              ? (parked_wins ? "disk not better than the RAM-parked match"
                                             : "disk not better than live resume")
                              : "no usable disk match";
        std::fprintf(stderr, "[strata diag] restore_from_disk_or_ram: %s "
                              "(disk_size=%zu, disk_best=%lld, ram_floor=%lld, parked=%lld, resume=%lld, "
                              "slot=%lld, prompt=%zu, cvec=%d, prompt_imgs=%zu)\n",
                     why, disk->views_size(), (long long) disk_match.tokens, (long long) ram_floor,
                     (long long) parked.tokens, (long long) resume, (long long) slot_tokens,
                     prompt.size(), (int) cvec, images.size());
        // Show the prompt's first/last few ids, then the manifest entries RANKED by their common
        // prefix with the prompt (the old first-4 hid the conversation's own entry whenever the
        // manifest held more than 4 — exactly the restart case the 2026-11-02 log shows). Each
        // entry also prints its ckpt_lens: the resume points best() could match past the ids'
        // own divergence (a turn boundary inside the common prefix IS a match even when the
        // live ids diverge above it).
        // The NORMAL case ("disk not better than live resume": the session already holds the
        // conversation) prints the dump only under STRATA_SPILL_DIAG=1 — every request of a
        // continuing conversation dumped ~20 lines (the 2026-11-08 log). The two cases worth a
        // look keep it. The dump reads the manifest itself, so it drains the writer first.
        const bool dump = disk->diag() || parked_wins || disk_match.tokens <= 0;
        if (dump) const_cast<ConversationDiskStore*>(disk)->flush_pending();
        if (dump && disk->size() > 0) {
            std::fprintf(stderr, "[strata diag]   prompt first 5 ids:");
            for (size_t i = 0; i < prompt.size() && i < 5; ++i)
                std::fprintf(stderr, " %d", (int) prompt32[i]);
            std::fprintf(stderr, " | last 5:");
            for (size_t i = prompt32.size() >= 5 ? prompt32.size() - 5 : 0; i < prompt32.size(); ++i)
                std::fprintf(stderr, " %d", (int) prompt32[i]);
            std::fprintf(stderr, "\n");
            struct Ranked { size_t idx; size_t cp; };
            std::vector<Ranked> ranked;
            ranked.reserve(disk->size());
            for (size_t i = 0; i < disk->size(); ++i) {
                const std::vector<int32_t>* e_ids = disk->entry_ids(i);
                if (e_ids == nullptr || e_ids->empty()) { ranked.push_back({i, 0}); continue; }
                const size_t cmp_n = std::min(e_ids->size(), prompt32.size());
                size_t d = 0;
                while (d < cmp_n && (*e_ids)[d] == prompt32[d]) ++d;
                ranked.push_back({i, d});
            }
            std::sort(ranked.begin(), ranked.end(),
                      [](const Ranked& a, const Ranked& b) { return a.cp > b.cp; });
            const size_t show = std::min<size_t>(4, ranked.size());
            for (size_t r = 0; r < show; ++r) {
                const size_t i = ranked[r].idx;
                const std::vector<int32_t>* e_ids = disk->entry_ids(i);
                if (e_ids == nullptr || e_ids->empty()) continue;
                std::fprintf(stderr, "[strata diag]   manifest[%zu] serial=%llu n_ids=%zu cp=%zu first 5:",
                             i, (unsigned long long) disk->entry_serial(i), e_ids->size(), ranked[r].cp);
                for (size_t k = 0; k < e_ids->size() && k < 5; ++k)
                    std::fprintf(stderr, " %d", (int) (*e_ids)[k]);
                std::fprintf(stderr, " | last 5:");
                for (size_t k = e_ids->size() >= 5 ? e_ids->size() - 5 : 0; k < e_ids->size(); ++k)
                    std::fprintf(stderr, " %d", (int) (*e_ids)[k]);
                const std::vector<ConversationImageKey>* e_imgs = disk->entry_imgs(i);
                std::fprintf(stderr, " imgs=%zu", e_imgs ? e_imgs->size() : 0);
                const std::vector<uint32_t>* e_lens = disk->entry_ckpt_lens(i);
                if (e_lens != nullptr && !e_lens->empty()) {
                    std::fprintf(stderr, " ckpt_lens=");
                    const size_t show_lens = std::min<size_t>(8, e_lens->size());
                    for (size_t k = 0; k < show_lens; ++k)
                        std::fprintf(stderr, "%s%u", k ? "," : "", (*e_lens)[k]);
                    if (e_lens->size() > show_lens) std::fprintf(stderr, "...");
                }
                std::fprintf(stderr, " cvec=%d\n", (int) cvec);
                // Show where the manifest and prompt diverge: compare byte by byte until
                // the first mismatch. This tells us exactly which token broke the prefix.
                const size_t cmp_n = std::min(e_ids->size(), prompt32.size());
                size_t diverge = 0;
                while (diverge < cmp_n && (*e_ids)[diverge] == prompt32[diverge]) ++diverge;
                if (diverge < cmp_n) {
                    std::fprintf(stderr, "[strata diag]     diverge at token %zu: manifest=%d prompt=%d\n",
                                 diverge, (int) (*e_ids)[diverge], (int) prompt32[diverge]);
                    // Show 3 tokens around the divergence point
                    const size_t show_start = diverge >= 3 ? diverge - 3 : 0;
                    const size_t show_end = std::min(diverge + 4, cmp_n);
                    std::fprintf(stderr, "[strata diag]     around divergence:");
                    for (size_t k = show_start; k < show_end; ++k) {
                        const char* mark = (k == diverge) ? ">>" : "  ";
                        std::fprintf(stderr, " %s[%zu]m=%d p=%d", mark, k, (int) (*e_ids)[k], (int) prompt32[k]);
                    }
                    std::fprintf(stderr, "\n");
                } else if (e_ids->size() < prompt32.size()) {
                    std::fprintf(stderr, "[strata diag]     manifest is a strict prefix of prompt "
                                         "(all %zu tokens match; prompt has %zu more)\n",
                                 e_ids->size(), prompt32.size() - e_ids->size());
                } else if (e_ids->size() == prompt32.size()) {
                    std::fprintf(stderr, "[strata diag]     manifest and prompt have the same length "
                                         "and all %zu tokens match — but best() still returned 0?\n", e_ids->size());
                }
            }
        }
        return std::nullopt;
    }
    // ── Escalation: the best disk match is not always readable — a multi-hundred-MiB whole-
    // conversation image can fail under RAM pressure (session_file_read's preflight / bad_alloc)
    // or a corrupt .bin. take() removes the failed entry from the manifest (its file stays on
    // disk), so instead of falling straight back to a full recompute, try the NEXT-best match:
    // a smaller pinned-prefix snapshot usually still fits and covers the system prompt, which is
    // the part worth saving. Bounded: three attempts, each a manifest scan and (on failure) a
    // cheap refused read — never a long drain of a big manifest.
    // The nowait readers may have matched a queued / in-flight image (its serial is not an entry
    // yet, or the write extends another entry's journal): the disk wins, so drain the writer now
    // and match again against what landed — take() reads files, never the queue.
    if (disk->nowait()) {
        const_cast<ConversationDiskStore*>(disk)->flush_pending();
        disk_match = const_cast<ConversationDiskStore*>(disk)->best(prompt32, images, cvec);
    }
    for (int attempt = 0; attempt < 3 && disk_match.tokens > ram_floor; ++attempt) {
        if (auto image = const_cast<ConversationDiskStore*>(disk)->take(disk_match, identity, limits)) {
            std::fprintf(stderr, "[strata diag] disk match: serial=%llu via=%s, tokens=%lld (prompt=%zu)\n",
                         (unsigned long long) disk_match.serial, disk_match.live ? "live/ckpt" : "ckpt",
                         (long long) disk_match.tokens, prompt.size());
            // Say what the match beat: the entries with the deepest common prefix and their
            // ckpt_lens — the resume points the restore could have offered. The 2026-11-02
            // post-restart log showed a pfx winning at 22 259 while the conversation's own
            // journal entry (38 329 tokens) sat unusable with ckpt_lens=[n-1] — invisible,
            // because the ranked dump only printed when NOTHING matched. One line per entry,
            // the top 3 by prefix; "<- restored" marks the winner.
            {
                struct Ranked { size_t idx; size_t cp; };
                std::vector<Ranked> ranked;
                ranked.reserve(disk->size());
                for (size_t i = 0; i < disk->size(); ++i) {
                    const std::vector<int32_t>* e_ids = disk->entry_ids(i);
                    if (e_ids == nullptr || e_ids->empty()) continue;
                    const size_t cmp_n = std::min(e_ids->size(), prompt32.size());
                    size_t d = 0;
                    while (d < cmp_n && (*e_ids)[d] == prompt32[d]) ++d;
                    ranked.push_back({i, d});
                }
                std::sort(ranked.begin(), ranked.end(),
                          [](const Ranked& a, const Ranked& b) { return a.cp > b.cp; });
                for (size_t r = 0; r < ranked.size() && r < 3; ++r) {
                    const std::vector<int32_t>* e_ids = disk->entry_ids(ranked[r].idx);
                    const std::vector<uint32_t>* e_lens = disk->entry_ckpt_lens(ranked[r].idx);
                    std::fprintf(stderr, "[strata diag]   ranked[%zu] serial=%llu n_ids=%zu cp=%zu",
                                 r, (unsigned long long) disk->entry_serial(ranked[r].idx),
                                 e_ids->size(), ranked[r].cp);
                    if (e_lens != nullptr && !e_lens->empty()) {
                        std::fprintf(stderr, " ckpt_lens=");
                        for (size_t k = 0; k < e_lens->size() && k < 8; ++k)
                            std::fprintf(stderr, "%s%u", k ? "," : "", (*e_lens)[k]);
                    }
                    std::fprintf(stderr, "%s\n",
                                 disk->entry_serial(ranked[r].idx) == disk_match.serial
                                     ? "  <- restored" : "");
                }
            }
            return image;
        }
        disk_match = const_cast<ConversationDiskStore*>(disk)->best(prompt32, images, cvec);
    }
    return std::nullopt;
}

} // namespace strata::core
