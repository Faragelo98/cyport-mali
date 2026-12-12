// metal_runtime.cpp, part: presentDrawable:, commit and present pacing.
// presentDrawable:, low_latency, commit (R1 step 2.4), game_fg_pacing, fg_pacer, in_flight,
// present_after_commit and the per-present log.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

void cb_present_drawable(CypMTLCommandBuffer* cb, objc::SEL, CypCAMetalDrawable* drw) {
    if (!cb || !drw) return;
    drw->presented = true;  // 0.1.303 (submit): the acquire guard (layer_next_drawable) reuses only drawables never presented
    ExclusiveRec lock(g_vk_cmd_mtx, kExPresentDrawable);  // the drawable's acquire semaphore and swapchain image state
    if (cb->pending_present && cb->pending_present != drw) g_stat_present_replaced.fetch_add(1, std::memory_order_relaxed);
    cb->pending_present = drw;
    cb_queue_present(cb, drw);
    CypMTLTexture* tex = drw->texture;
    if (drw->composite) {
        // The composite copy (recorded at commit) is this drawable's only swapchain write.
        if (!drw->acquire_taken && drw->acquire_sem != VK_NULL_HANDLE) {
            if (cb->acquire_sem == VK_NULL_HANDLE) {
                cb->acquire_sem = drw->acquire_sem;
                drw->acquire_taken = true;
            } else {
                CYP_LOGW(kTag, "presentDrawable: cmdbuf %p already waits on another acquire semaphore (image %u)",
                         static_cast<void*>(cb), drw->image_index);
            }
        }
        return;
    }
    // Only take the acquire semaphore if no earlier command buffer already waited on it.
    if (tex && tex->pending_acquire_sem != VK_NULL_HANDLE) {
        if (cb->acquire_sem == VK_NULL_HANDLE) {
            cb->acquire_sem = tex->pending_acquire_sem;
            tex->pending_acquire_sem = VK_NULL_HANDLE;
        } else if (cb->acquire_sem != tex->pending_acquire_sem) {
            CYP_LOGW(kTag, "presentDrawable: cmdbuf %p already waits on another acquire semaphore (image %u)",
                     static_cast<void*>(cb), drw->image_index);
        }
    }
}
// Present of a committed command buffer, run after g_vk_cmd_mtx is released (vkQueuePresentKHR can block in the
// Android BufferQueue, and the frame pacing / statistics logging that follows reads /proc).
// The drawable's fields are copied under the lock: the completion thread may release the drawable meanwhile.
struct PendingPresent {
    bool active = false;
    uint32_t image_index = 0;
    uint64_t swap_gen = 0;
    VkSemaphore wait_sem = VK_NULL_HANDLE;  // render_done_sem: destroyed only after the present call (see below)
    uint64_t submit_seq = 0;
    // Frame generation: swapchain images with the generated frames, presented before the frame itself.
    uint32_t gen_count = 0;
    uint32_t gen_image[fg_present::kMaxGen]{};
    VkSemaphore gen_sem[fg_present::kMaxGen]{};
    // Event values the present must wait for (present gate, 0.1.242); its events are retained here and released by
    // present_after_commit or by the present thread after the hold.
    PresentGate gate;
};
void present_after_commit(const PendingPresent& pp);

// Low latency without frame generation (0.1.169; since 0.1.198 a launcher / in-game setting, set_low_latency, off by
// default - up to 0.1.197 on unless the marker file cyport_no_low_latency existed). in_flight keeps the game at most one frame ahead of the GPU, yet log 125839
// (no frame generation, GPU-bound, 45 ms per frame) had every frame committed 50 ms before it was on screen while the
// committing thread waited only 7-10 ms for the frame before: the work of frame N queued behind frame N-1 while N was
// still being recorded, so each frame started - and read its input - about a GPU frame before the GPU could begin it.
// Now the committing thread, after that wait, sleeps so that the first command buffer of the next frame reaches the
// GPU about kMarginNs before the GPU runs out of work. The delay is learned frame by frame:
// queue = (GPU finished frame N-1) - (first command buffer of frame N submitted); positive: that work waited, the next
// frame may start later; negative: the GPU sat idle, start sooner.
// 0.1.173: the queue of the FIRST command buffer is not enough. Log 154338 (0.1.172, no frame generation, CPU-bound
// under the perf trace): GPU busy 57 %, yet the delay grew to 21 ms on average (max 38) and fps fell from ~20 to
// 15-17: the game committed a small command buffer at the start of each frame, which did wait behind the frame
// before, but the bulk of the frame came much later and the GPU then idled. Now the GPU idle time between the ends
// of two frames (wall time minus GPU busy time, smoothed) is measured as well; once it exceeds kStarveNs per frame
// the delay is cut by that much instead of being raised: the delay can only stay where the GPU never runs dry.
namespace low_latency {
constexpr int64_t kStarveNs = 2'000'000;
constexpr int64_t kMarginNs = 3'000'000;
constexpr int64_t kMaxDelayNs = 50'000'000;
constexpr int64_t kGapNs = 250'000'000;
std::atomic<bool> g_on{false};

// The first command buffer committed after a present, keyed by that present's submission (written under g_submit_mtx
// in submission order -- under the exclusive recording lock until 2026-11-30 --, read by the committing thread of the
// next present).
std::atomic<uint64_t> g_await_after{0};
struct FirstSubmit {
    std::atomic<uint64_t> after{0};
    std::atomic<int64_t> ns{0};
};
FirstSubmit g_first[4];

// Called by every commit with its submission number (cb_number_locked), in submission order.
void note_commit(uint64_t seq, int64_t submit_ns, bool presents) CYP_REQUIRES(g_submit_mtx) {
    if (presents) {
        g_await_after.store(seq, std::memory_order_relaxed);
        return;
    }
    uint64_t after = g_await_after.load(std::memory_order_relaxed);
    if (after == 0 || !g_await_after.compare_exchange_strong(after, 0, std::memory_order_relaxed)) return;
    FirstSubmit& f = g_first[after % 4];
    f.ns.store(submit_ns, std::memory_order_relaxed);
    f.after.store(after, std::memory_order_release);
}

std::mutex g_mtx;
int64_t g_delay_ns CYP_GUARDED_BY(g_mtx) = 0;
int64_t g_last_ns CYP_GUARDED_BY(g_mtx) = 0;
// GPU idle per frame: the previous frame's GPU end and the busy counter at that call, and the smoothed idle time.
int64_t g_done_last CYP_GUARDED_BY(g_mtx) = 0, g_busy_last CYP_GUARDED_BY(g_mtx) = 0;
int64_t g_starve_ema CYP_GUARDED_BY(g_mtx) = 0;
// Statistics for the "Present" log line.
uint64_t g_frames CYP_GUARDED_BY(g_mtx) = 0, g_measured CYP_GUARDED_BY(g_mtx) = 0, g_idle CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_starved CYP_GUARDED_BY(g_mtx) = 0;
double g_sleep_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_sleep_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_queue_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_idle_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_starve_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0;

// How long the committing thread of an ordinary present should sleep before the game starts its next frame.
// `prev_present_seq`: the submission of the frame before (already finished on the GPU when this is called).
int64_t frame_start_delay(uint64_t prev_present_seq) {
    if (!g_on.load(std::memory_order_relaxed)) return 0;
    const int64_t now = mono_now_ns();
    int64_t first = 0;
    if (prev_present_seq != 0) {
        const FirstSubmit& f = g_first[prev_present_seq % 4];
        if (f.after.load(std::memory_order_acquire) == prev_present_seq) first = f.ns.load(std::memory_order_relaxed);
    }
    const int64_t done_prev = prev_present_seq ? gpu_done_ns(prev_present_seq) : 0;
    const int64_t busy = static_cast<int64_t>(g_stat_gpu_busy_ns.load(std::memory_order_relaxed));
    std::lock_guard lk(g_mtx);
    if (g_last_ns == 0 || now - g_last_ns > kGapNs) {  // first frame, loading, background: start from no delay
        g_last_ns = now;
        g_delay_ns = 0;
        g_done_last = done_prev;
        g_busy_last = busy;
        g_starve_ema = 0;
        return 0;
    }
    g_last_ns = now;
    ++g_frames;
    if (done_prev != 0 && g_done_last != 0 && done_prev > g_done_last) {
        // Between the GPU ends of two frames: whatever of that span the GPU was not busy, it waited for us.
        const int64_t idle = std::max<int64_t>(0, (done_prev - g_done_last) - (busy - g_busy_last));
        g_starve_ema = (3 * g_starve_ema + idle) / 4;
        g_starve_sum_ms += static_cast<double>(idle) / 1e6;
    }
    if (done_prev != 0) {
        g_done_last = done_prev;
        g_busy_last = busy;
    }
    if (g_starve_ema > kStarveNs) {
        // The GPU runs dry: the frame is limited by the CPU (or by this delay). Start sooner.
        g_delay_ns = std::max<int64_t>(0, g_delay_ns - g_starve_ema);
        ++g_starved;
    } else if (first != 0 && done_prev != 0) {
        const int64_t queue = done_prev - first;
        g_delay_ns = std::clamp<int64_t>(g_delay_ns + (queue - kMarginNs) / 2, 0, kMaxDelayNs);
        ++g_measured;
        g_queue_sum_ms += static_cast<double>(std::max<int64_t>(queue, 0)) / 1e6;
        if (queue < 0) {
            ++g_idle;
            g_idle_sum_ms += static_cast<double>(-queue) / 1e6;
        }
    }
    const double ms = static_cast<double>(g_delay_ns) / 1e6;
    g_sleep_sum_ms += ms;
    g_sleep_max_ms = std::max(g_sleep_max_ms, ms);
    return g_delay_ns;
}

// Appends this window's numbers to the "Present" log line and starts a new window.
std::string take_stats() {
    std::lock_guard lk(g_mtx);
    char buf[448];
    if (!g_on.load(std::memory_order_relaxed)) {
        std::snprintf(buf, sizeof(buf), " | low latency off");
    } else {
        const double n = g_frames ? static_cast<double>(g_frames) : 1.0;
        const double m = g_measured ? static_cast<double>(g_measured) : 1.0;
        std::snprintf(buf, sizeof(buf),
                      " | low latency: next frame started later by avg %.1f max %.1f ms, its first GPU work queued "
                      "behind the frame before avg %.1f ms, GPU idle waiting for it in %llu of %llu frames (avg %.1f ms); "
                      "GPU idle between frame ends avg %.1f ms, %llu of %llu frames with the GPU running dry (delay cut)",
                      g_sleep_sum_ms / n, g_sleep_max_ms, g_queue_sum_ms / m, static_cast<unsigned long long>(g_idle),
                      static_cast<unsigned long long>(g_measured), g_idle ? g_idle_sum_ms / static_cast<double>(g_idle) : 0.0,
                      g_starve_sum_ms / n, static_cast<unsigned long long>(g_starved),
                      static_cast<unsigned long long>(g_frames));
    }
    g_frames = g_measured = g_idle = g_starved = 0;
    g_sleep_sum_ms = g_sleep_max_ms = g_queue_sum_ms = g_idle_sum_ms = g_starve_sum_ms = 0.0;
    return buf;
}
}  // namespace low_latency

// --- Commit (R1 step 2.4, 2026-11-30; docs/runtime-audit.md) ----------------------------------------------------
// Until then every commit held g_vk_cmd_mtx exclusively (47.6 of the 58-132 exclusive acquisitions per frame in
// 0.1.223). Now:
//   * a commit that presents, touched the swapchain (a render pass into a swapchain image, an acquire semaphore to
//     wait on), carries generated frames, runs while the frame probe records its frame, or runs in legacy lock mode
//     still holds g_vk_cmd_mtx exclusively: it records the present's swapchain work (composite, frame generation,
//     layout barrier, flash probe), which reads and sets state that only exclusive sections touch;
//   * every other commit holds only its own command buffer in recording mode (RecGuard: g_vk_cmd_mtx shared + the
//     buffer's rec_mtx) and ends its recording there, in parallel with other threads' recording and commits.
// Both then take g_submit_mtx (SubmitLock) for everything whose order matters: the submission number, the event-order
// check, the low-latency and frame-probe bookkeeping, the init batch flush, trace / GPU timing, the vkQueueSubmit calls
// (prior chunks, then the buffer) and the hand-over to the completion thread, so submission number order == queue
// order == completion order. The exclusive path takes g_submit_mtx right away (as before, the number is assigned
// first); the recording-mode path ends its recording before it, so other commits wait only for submissions.
// The reaping of finished command buffers and released resources runs after every lock is dropped (M4; inside the
// exclusive section in legacy lock mode, as up to then).
bool commit_needs_exclusive(const CypMTLCommandBuffer* cb, const fg_present::Frame& fg_frame) {
    return legacy_recording_lock() || cb->pending_present != nullptr || cb->swap_passes > 0 ||
           cb->swapchain_transitioned || cb->acquire_sem != VK_NULL_HANDLE || fg_frame.count > 0 ||
           frame_probe::active();
}
void cb_commit_locked(CypMTLCommandBuffer* cb, PendingPresent& pp, fg_present::Frame& fg_frame,
                      const RecOrExclusive& lock) CYP_REQUIRES_SHARED(g_vk_cmd_mtx);

void cb_commit(CypMTLCommandBuffer* cb, objc::SEL) {
    if (!cb || !g_vk || cb->committed) return;
    cb->committed = true;
    cb->commit_call_ns = mono_now_ns();
    cb->commit_tid = static_cast<int32_t>(gettid());
    cb->lock_wait_at_commit_ns = stage0::rec_lock_wait_ns();
    cb->presents = cb->pending_present != nullptr;
    PendingPresent pp;
    // Frame generation: what the engine plans for this frame and a swapchain image per generated frame. Before the
    // recording lock, because the wait for an image can take a display refresh.
    fg_present::Frame fg_frame;
    // 0.1.303 (submit): LSFG stays out while the game's own FSR 3 frame generation runs. plan() already holds out
    // while the MetalFX interpolator runs (game_fg::active); this is the FSR 3 half: its presents already alternate
    // generated and real frames, and generating more from them would acquire a swapchain image per generated frame
    // for frames made out of generated frames. The query is cached for 100 ms (external_fg).
    if (!external_fg::active(mono_now_ns())) fg_present::plan(cb, fg_frame);
    cb->commit_unlocked_ns = mono_now_ns();
    const bool legacy = legacy_recording_lock();
    const bool exclusive = legacy || commit_needs_exclusive(cb, fg_frame);
    hot_add(exclusive ? kHotCommitExclusive : kHotCommitShared);
    {
        RecOrExclusive lock(cb, exclusive, kExCommit);
        cb_commit_locked(cb, pp, fg_frame, lock);
        if (legacy) {  // MetalDebugOptions::legacy_recording_lock: inside the exclusive section, as up to 2026-11-30
            reap_completed_cmds();
            reap_released_resources();
        }
    }
    // The command buffer has its submission number (g_last_submitted_seq >= it): its args ring chunks may now get
    // their retire tickets fixed (R3).
    args_release_refs(cb);
    if (!legacy) {
        reap_completed_cmds();
        reap_released_resources();
    }
    if (pp.active) present_after_commit(pp);
}

// Submission number and the bookkeeping that must follow submission order (first part of the g_submit_mtx section).
void cb_number_locked(CypMTLCommandBuffer* cb) CYP_REQUIRES(g_submit_mtx) {
    cb->submit_seq = ++g_next_submit_seq;
    g_last_submitted_seq.store(cb->submit_seq, std::memory_order_relaxed);
    ev_order::on_commit(cb, cb->submit_seq);
    cb->submit_ns = mono_now_ns();
    low_latency::note_commit(cb->submit_seq, cb->submit_ns, cb->pending_present != nullptr);
    frame_probe::on_commit(cb);
    cb->status.store(2, std::memory_order_release);  // MTLCommandBufferStatusCommitted
}

void cb_submit_locked(CypMTLCommandBuffer* cb, PendingPresent& pp, fg_present::Frame& fg_frame)
    CYP_REQUIRES(g_submit_mtx);
void cb_record_present_locked(CypMTLCommandBuffer* cb, fg_present::Frame& fg_frame) CYP_REQUIRES(g_vk_cmd_mtx);

void cb_commit_locked(CypMTLCommandBuffer* cb, PendingPresent& pp, fg_present::Frame& fg_frame,
                      const RecOrExclusive& lock) CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
    if (!lock.exclusive()) {
        // Recording mode: only this command buffer (commit_needs_exclusive said it has no swapchain work).
        if (cb->cmd != VK_NULL_HANDLE) {
            flush_compute_writes_locked(cb);  // host reads / later command buffers see the last dispatches
            vkEndCommandBuffer(cb->cmd);
        }
        SubmitLock order;
        cb_number_locked(cb);
        if (cb->cmd == VK_NULL_HANDLE) {
            enqueue_completion(cb, VK_NULL_HANDLE);
            return;
        }
        cb_submit_locked(cb, pp, fg_frame);
        return;
    }
    HeldExclusively ex(lock);
    SubmitLock order;
    cb_number_locked(cb);
    if (cb->cmd == VK_NULL_HANDLE) {
        enqueue_completion(cb, VK_NULL_HANDLE);
        return;
    }
    flush_compute_writes_locked(cb);  // host reads / later command buffers see the last dispatches
    cb_record_present_locked(cb, fg_frame);
    vkEndCommandBuffer(cb->cmd);
    cb_submit_locked(cb, pp, fg_frame);
}

// The present's swapchain work at the end of a presenting command buffer (exclusive commits only).
void cb_record_present_locked(CypMTLCommandBuffer* cb, fg_present::Frame& fg_frame) CYP_REQUIRES(g_vk_cmd_mtx) {
    const char* present_sync = "none";
    if (cb->pending_present && cb->pending_present->composite) {
        // Generated frames first (they lie before this frame in time), then the frame itself.
        fg_present::record(cb, cb->pending_present, fg_frame);
        record_drawable_composite(cb, cb->pending_present);
        cb->swapchain_transitioned = true;
        present_sync = fg_frame.count ? "composite copy + generated frames" : "composite copy";
    } else if (cb->pending_present && cb->pending_present->texture &&
        !cb->swapchain_transitioned &&
        cb->pending_present->texture->vk_img.image != VK_NULL_HANDLE) {
        CypMTLTexture* ptex = cb->pending_present->texture;
        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.image = ptex->vk_img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.dstAccessMask = 0;
        VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        if (ptex->vk_img.current_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
            // Rendered by an earlier command buffer: keep the contents (no UNDEFINED transition) and
            // make this submission's semaphore signal wait for those color writes.
            bar.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            bar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            bar.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            present_sync = "cross-cmdbuf";
        } else {
            // Nothing ever rendered into this drawable: only a layout transition is needed.
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            bar.srcAccessMask = 0;
            present_sync = "undefined->present (drawable never rendered)";
            ptex->vk_img.current_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        }
        vkCmdPipelineBarrier(cb->cmd, src_stage, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bar);
        cb->swapchain_transitioned = true;
    } else if (cb->pending_present) {
        present_sync = "same-cmdbuf render pass";
    }
    if (cb->pending_present || cb->swap_passes > 0) {
        static std::atomic<uint32_t> s_commit_logs{0};
        if (s_commit_logs.fetch_add(1, std::memory_order_relaxed) < 12) {
            CYP_LOGI(kTag, "Commit cmdbuf=%p swap_passes=%u present=%d image=%d acquire_wait=%d sync=%s",
                     static_cast<void*>(cb), cb->swap_passes, cb->pending_present ? 1 : 0,
                     cb->pending_present ? static_cast<int>(cb->pending_present->image_index) : -1,
                     cb->acquire_sem != VK_NULL_HANDLE ? 1 : 0, present_sync);
        }
    }
    if (cb->pending_present) flash_probe::record_locked(cb, present_sync);
}

// --- Submit batching (0.1.303) ---------------------------------------------------------------------------
// Up to 0.1.302 every committed command buffer was its own vkQueueSubmit (plus one per earlier chunk), and the
// completion thread waited on one fence per command buffer: 33-51 submits and 46-49 vkWaitForFences calls per
// frame in the 0.1.302 logs (Night City 49.4/48.3, benchmark collapse 50.9/48.2), with the submit section itself
// costing 23.8 ms/frame of GPU starvation in the collapse window. Consecutive non-presenting command buffers now
// ride in one vkQueueSubmit call instead, flushed on present, shared-event signal, CPU readback (waitUntilCompleted),
// vkDeviceWaitIdle, or a batch cap. What is preserved exactly, per entry:
//   * order: entries are submitted in submission-number order, and the completion queue is fed in the same order;
//     a batch is one vkQueueSubmit call, whose VkSubmitInfo entries execute in order;
//   * semaphores: each entry keeps its own waits and signals in its own VkSubmitInfo (nothing is merged across
//     entries), so the acquire / generated-frame / render-done dependencies are the per-command-buffer ones;
//   * chunks: a buffer's earlier chunks fold into its own VkSubmitInfo, ahead of it — exact, because today each
//     chunk is its own vkQueueSubmit with no fence and no signals, and the waits sit on the first chunk (or the
//     buffer); one submit with the same waits, the chunks and the buffer in order, and the signals on it, executes
//     identically, in order. The only difference on failure: today a failed chunk still leaves earlier chunks
//     submitted; the batched call submits nothing at all — on a failed submit the device is lost anyway (_exit(75)).
//   * the init batch still submits immediately at each commit, ahead of the batch (queue order: init, then batch).
// The fence: one vkQueueSubmit call takes one fence, so the batch shares one — the last non-null fence in batch
// order. It signals only when the whole call completed, so every entry's completion may wait on it: the first
// entry's wait blocks, the rest return at once, and the completion thread skips those waits by flush id
// (submit_completion.inl). The owner entry retires the fence; the other entries' fences were never submitted and
// go back to the free list. A batch with no fence at all (every entry fenceless) submits with VK_NULL_HANDLE, as
// those command buffers did before. Completion granularity is coarser within a batch: a command buffer's handlers
// and MTLSharedEvent signals fire when the whole batch finished, not when its own work finished — the batch is at
// most 8 buffers committed moments apart, and anything that must not wait (a present, a signal, a CPU readback)
// flushes first. The completion thread's per-entry done time is the batch fence time for the same reason; the
// hangcheck clock still starts at the flush (queued_ns), so the 1 s arming threshold cannot be tripped by time an
// entry spent pending.
// Flush triggers (all under g_submit_mtx; a pending batch never holds a presenting entry, because a presenting
// commit flushes synchronously in its own cb_submit_locked, so the present below is always the last entry):
//   * present, shared-event signal, batch cap (below), waitUntilCompleted (cb_wait_completed), vkDeviceWaitIdle
//     (the swapchain paths and the frame-generation targets: a wait-idle only covers work on the queue).
// Timeline semaphore (worker 1, 0.1.303): each entry's MTLSharedEvent waits/signals ride on the batched
// vkQueueSubmit as a VkTimelineSemaphoreSubmitInfo in that entry's pNext chain (see
// submit_batch_flush_locked below). The batch fence is still a fence: replacing the completion thread's
// vkWaitForFences loop with a wait on a queue timeline semaphore (vkWaitSemaphores, value = each entry's
// submit_seq, signalled at the end of the batch) is still future work — the batch id and the per-entry
// submit_seq already exist for exactly that.
constexpr size_t kSubmitBatchCap = 8;  // command buffers per vkQueueSubmit (8-16 briefed; 8 is the conservative end)

struct SubmitBatchEntry {
    CypMTLCommandBuffer* cb = nullptr;
    std::vector<VkCommandBuffer> cmds;  // prior_cmds first, then cb->cmd (one VkSubmitInfo for the whole entry)
    VkSemaphore wait_sems[1 + fg_present::kMaxGen]{};
    VkPipelineStageFlags wait_stages[1 + fg_present::kMaxGen]{};
    uint32_t n_wait = 0;
    VkSemaphore signal_sems[1 + fg_present::kMaxGen]{};
    uint32_t n_signal = 0;
    VkFence fence = VK_NULL_HANDLE;               // cb->fence (recycled unless it is the batch's fence)
    VkSemaphore acquire_sem = VK_NULL_HANDLE;     // cb->acquire_sem (retired with the entry)
    VkSemaphore render_done_sem = VK_NULL_HANDLE; // cb->render_done_sem (presenting entry: goes to the present)
    fg_present::Frame fg_frame;                   // generated frames (done_sem assigned at enqueue)
    CmdOwnedHandles owned;                        // pool, render passes, framebuffers, secondaries
    bool presents = false;
};
std::vector<SubmitBatchEntry> g_submit_batch CYP_GUARDED_BY(g_submit_mtx);
uint64_t g_submit_batch_id CYP_GUARDED_BY(g_submit_mtx) = 0;
std::atomic<uint64_t> g_stat_submit_batches{0}, g_stat_submit_batched{0};

// Submits every pending entry in one vkQueueSubmit call, then hands each to the completion thread and retires it,
// in submission order. Returns the batch's vkQueueSubmit result (VK_SUCCESS when the batch was empty). Requires
// g_submit_mtx; callers that do not hold it take SubmitLock first (cb_wait_completed, the vkDeviceWaitIdle paths).
// The present is filled in by the presenting commit itself (cb_submit_locked, from its own entry data) after this
// returns: a pending batch never holds a presenting entry.
VkResult submit_batch_flush_locked() CYP_REQUIRES(g_submit_mtx) {
    if (g_submit_batch.empty()) return VK_SUCCESS;
    std::vector<SubmitBatchEntry> batch;
    batch.swap(g_submit_batch);
    const uint64_t batch_id = ++g_submit_batch_id;
    static std::atomic<bool> s_logged{false};
    if (!s_logged.exchange(true, std::memory_order_relaxed)) {
        CYP_LOGI(kTag, "Submit batching (0.1.303): up to %zu command buffers per vkQueueSubmit, one fence per batch "
                 "(shared by its completion entries), flushed on present, shared-event signal, waitUntilCompleted, "
                 "vkDeviceWaitIdle, or %zu buffers", kSubmitBatchCap, kSubmitBatchCap);
    }
    // Each entry's MTLSharedEvent waits/signals (worker 1, 0.1.303): snapshot under g_cbsync_mtx before the
    // queue lock (lock order g_submit_mtx -> g_cbsync_mtx, as in ev_order::on_commit); the completion thread
    // takes the CbSyncInfo only in enqueue_completion, after this submit. Plain MTLEvent entries ride along
    // for the diagnostics / present gate but never get a timeline op (shared == false). The attach calls take
    // g_timeline_mtx internally and record the GPU high-water mark: a wait attaches only for a value already
    // signalled on the GPU, a signal only for a value above the mark (timeline_attach_wait/signal). The ops
    // ride on the batched vkQueueSubmit below as a VkTimelineSemaphoreSubmitInfo in each entry's pNext chain.
    struct EntryTimelineOps {
        VkSemaphore wait_sems[8]{};
        uint64_t wait_values[8]{};
        uint32_t n_wait = 0;
        VkSemaphore signal_sems[8]{};
        uint64_t signal_values[8]{};
        uint32_t n_signal = 0;
        uint32_t dropped = 0;  // shared-event ops skipped only because the per-entry arrays ran out
    };
    constexpr uint32_t kMaxTl = 8;  // timeline ops per command buffer; the FSR 3 pacing events use <= 2
    std::vector<EntryTimelineOps> tl_ops(batch.size());
    if (g_vk->supports_timeline_semaphore()) {
        for (size_t bi = 0; bi < batch.size(); ++bi) {
            SubmitBatchEntry& be = batch[bi];
            EntryTimelineOps& tlo = tl_ops[bi];
            std::vector<EventWait> ev_waits;
            std::vector<EventSignal> ev_signals;
            {
                std::lock_guard clock(g_cbsync_mtx);
                auto it = g_cbsync.find(be.cb);
                if (it != g_cbsync.end()) {
                    ev_waits = it->second.waits;
                    ev_signals = it->second.signals;
                }
            }
            for (const EventWait& w : ev_waits) {
                if (!w.shared) continue;
                // Capacity first: timeline_attach_signal must not run for an op that cannot be attached — a
                // signal it records in the GPU high-water mark has to reach the submit, or a later wait could
                // block on a value the GPU never signalled. (Same check for waits, for symmetry.)
                if (tlo.n_wait >= kMaxTl) { ++tlo.dropped; continue; }
                VkSemaphore sem = VK_NULL_HANDLE;
                if (timeline_attach_wait(w.event, w.target, sem)) {
                    tlo.wait_sems[tlo.n_wait] = sem;
                    tlo.wait_values[tlo.n_wait] = w.target;
                    ++tlo.n_wait;
                }
                // Attach returning false is normal (a wait for a value nobody signalled yet keeps the present
                // gate); it is not a dropped op.
            }
            for (const EventSignal& s : ev_signals) {
                if (!s.shared) continue;
                if (tlo.n_signal >= kMaxTl) { ++tlo.dropped; continue; }
                VkSemaphore sem = VK_NULL_HANDLE;
                if (timeline_attach_signal(s.event, s.target, sem)) {
                    tlo.signal_sems[tlo.n_signal] = sem;
                    tlo.signal_values[tlo.n_signal] = s.target;
                    ++tlo.n_signal;
                }
            }
            if (tlo.dropped != 0) {
                static std::atomic<uint32_t> s_tl_cap_logs{0};
                if (s_tl_cap_logs.fetch_add(1, std::memory_order_relaxed) < 4) {
                    CYP_LOGW(kTag, "Timeline semaphore ops capped at %u per command buffer: %u shared-event "
                             "waits/signals of this command buffer keep the CPU-only machinery", kMaxTl,
                             tlo.dropped);
                }
            }
        }
    }
    // One VkSubmitInfo per entry, each with its own waits and signals (binary semaphores first, then the
    // entry's timeline ops). The combined arrays live in `sem_arrays` until the vkQueueSubmit below returns,
    // as do the VkTimelineSemaphoreSubmitInfo chains they point at; the command buffers point into the
    // entries, which live in `batch` for the whole call.
    struct EntrySemArrays {
        std::vector<VkSemaphore> wait_sems;
        std::vector<VkPipelineStageFlags> wait_stages;
        std::vector<uint64_t> wait_values;
        std::vector<VkSemaphore> signal_sems;
        std::vector<uint64_t> signal_values;
        VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    };
    std::vector<EntrySemArrays> sem_arrays(batch.size());
    std::vector<VkSubmitInfo> infos;
    infos.reserve(batch.size());
    for (size_t bi = 0; bi < batch.size(); ++bi) {
        SubmitBatchEntry& e = batch[bi];
        EntrySemArrays& sa = sem_arrays[bi];
        const EntryTimelineOps& tlo = tl_ops[bi];
        sa.wait_sems.reserve(e.n_wait + tlo.n_wait);
        sa.wait_stages.reserve(e.n_wait + tlo.n_wait);
        sa.wait_values.reserve(e.n_wait + tlo.n_wait);
        for (uint32_t i = 0; i < e.n_wait; ++i) {
            sa.wait_sems.push_back(e.wait_sems[i]);
            sa.wait_stages.push_back(e.wait_stages[i]);
            sa.wait_values.push_back(0);  // binary semaphore: value ignored
        }
        for (uint32_t i = 0; i < tlo.n_wait; ++i) {
            sa.wait_sems.push_back(tlo.wait_sems[i]);
            sa.wait_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            sa.wait_values.push_back(tlo.wait_values[i]);
        }
        sa.signal_sems.reserve(e.n_signal + tlo.n_signal);
        sa.signal_values.reserve(e.n_signal + tlo.n_signal);
        for (uint32_t i = 0; i < e.n_signal; ++i) {
            sa.signal_sems.push_back(e.signal_sems[i]);
            sa.signal_values.push_back(0);  // binary semaphore: value ignored
        }
        for (uint32_t i = 0; i < tlo.n_signal; ++i) {
            sa.signal_sems.push_back(tlo.signal_sems[i]);
            sa.signal_values.push_back(tlo.signal_values[i]);
        }
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = static_cast<uint32_t>(sa.wait_sems.size());
        si.pWaitSemaphores = sa.wait_sems.empty() ? nullptr : sa.wait_sems.data();
        si.pWaitDstStageMask = sa.wait_stages.empty() ? nullptr : sa.wait_stages.data();
        si.commandBufferCount = static_cast<uint32_t>(e.cmds.size());
        si.pCommandBuffers = e.cmds.data();
        si.signalSemaphoreCount = static_cast<uint32_t>(sa.signal_sems.size());
        si.pSignalSemaphores = sa.signal_sems.empty() ? nullptr : sa.signal_sems.data();
        if (tlo.n_wait != 0 || tlo.n_signal != 0) {
            sa.tl.waitSemaphoreValueCount = static_cast<uint32_t>(sa.wait_values.size());
            sa.tl.pWaitSemaphoreValues = sa.wait_values.data();
            sa.tl.signalSemaphoreValueCount = static_cast<uint32_t>(sa.signal_values.size());
            sa.tl.pSignalSemaphoreValues = sa.signal_values.data();
            si.pNext = &sa.tl;
        }
        infos.push_back(si);
    }
    // The batch fence: the last non-null fence in batch order (see the header comment).
    VkFence batch_fence = VK_NULL_HANDLE;
    size_t fence_owner = batch.size();  // none
    for (size_t i = batch.size(); i-- > 0;) {
        if (batch[i].fence != VK_NULL_HANDLE) {
            batch_fence = batch[i].fence;
            fence_owner = i;
            break;
        }
    }
    VkResult sub_res = VK_SUCCESS;
    // 0.1.311 task 3 (non-coherent HOST_CACHED): CPU writes into shared buffers reach the GPU only after a
    // flush. One batched call for every live non-coherent mapped buffer, before the queue lock: the game
    // writes through `contents` with no hook, so the flush is conservative (all of them, not just the ones
    // this batch references). A no-op on coherent-only devices.
    if (g_vk) g_vk->flush_noncoherent_host_writes();
    // The batched submit below is one vkQueueSubmit call (worker 5); the MTLSharedEvent timeline ops ride on
    // it through each entry's VkTimelineSemaphoreSubmitInfo pNext (built above), not through vkQueueSubmit2.
    const int64_t qlock_t0 = mono_now_ns();
    std::unique_lock qlock(g_vk->queue_mutex());  // the submit below; released before the failure handling
    if (const uint64_t qw = static_cast<uint64_t>(mono_now_ns() - qlock_t0); qw > 50'000) {
        g_stat_qlock_waits.fetch_add(1, std::memory_order_relaxed);
        g_stat_qlock_wait_ns.fetch_add(qw, std::memory_order_relaxed);
        uint64_t mx = g_stat_qlock_wait_max_ns.load(std::memory_order_relaxed);
        while (qw > mx && !g_stat_qlock_wait_max_ns.compare_exchange_weak(mx, qw, std::memory_order_relaxed)) {
        }
    }
    sub_res = vkQueueSubmit(g_vk->graphics_queue(), static_cast<uint32_t>(infos.size()), infos.data(), batch_fence);
    qlock.unlock();
    const int64_t queued_ns = mono_now_ns();
    for (SubmitBatchEntry& e : batch) e.cb->queued_ns = queued_ns;
    g_stat_submit_batches.fetch_add(1, std::memory_order_relaxed);
    g_stat_submit_batched.fetch_add(batch.size(), std::memory_order_relaxed);
    if (sub_res != VK_SUCCESS) {
        g_submit_failed.store(true, std::memory_order_release);  // before enqueue_completion below (R6)
        static std::atomic<uint64_t> s_submit_fail{0};
        uint64_t nfail = s_submit_fail.fetch_add(1, std::memory_order_relaxed) + 1;
        if (nfail == 1) {
            CYP_LOGE(kTag, "vkQueueSubmit failed: %d%s at frame %llu (batch of %zu command buffers, pipelines "
                     "created=%llu). A GPU fault in an EARLIER submission is the usual cause; nothing will render "
                     "from here on.",
                     static_cast<int>(sub_res), sub_res == VK_ERROR_DEVICE_LOST ? " (DEVICE_LOST)" : "",
                     static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)),
                     batch.size(),
                     static_cast<unsigned long long>(g_pipelines_created.load(std::memory_order_relaxed)));
            dump_recent_submits();
            dump_breadcrumbs();
            if (sub_res == VK_ERROR_DEVICE_LOST && g_vk) {
                g_gpu_device_lost.store(true, std::memory_order_relaxed);
                const std::vector<uint64_t> fault_addrs = g_vk->log_device_fault();
                std::vector<uint64_t> wild;
                for (uint64_t a : fault_addrs) {
                    if (!describe_fault_address(a) && a >= 0x100000) wild.push_back(a);
                }
                scan_buffers_for_fault_pointers(std::move(wild));
                // A lost device never recovers here, and the Adreno driver crashes (SIGSEGV inside
                // vulkan.adreno.so) a few seconds later when the game keeps using it. End the run cleanly
                // instead: the log is complete and the faulting shader is already disabled for the next launch.
                CYP_LOGE(kTag, "GPU device lost: ending the run now (exit code 75). Start the game again; the "
                         "shader blamed above runs as a stub from the next launch.");
                // Without breadcrumbs nothing above names the faulting unit: ask the next run to record them
                // (cp2077_runner.cpp reads and removes this file, which sits next to the logs).
                if (!g_bc_forensic) {
                    std::string dir;
                    {
                        std::lock_guard dlock(g_dump_mtx);
                        dir = g_debug_opts.dump_dir;
                    }
                    const size_t slash = dir.rfind('/');
                    if (slash != std::string::npos && slash > 0) {
                        const std::string once = dir.substr(0, slash) + "/cyport_breadcrumbs_next_run";
                        if (FILE* f = std::fopen(once.c_str(), "w")) {
                            std::fclose(f);
                            CYP_LOGW(kTag, "The next launch records forensic GPU breadcrumbs (one run): repeat the "
                                     "same steps and its log names the faulting pass or dispatch");
                        }
                    }
                }
                flush_log();
                const int log_fd = get_log_file_fd();
                if (log_fd >= 0) ::fsync(log_fd);
                // Keep the pipelines compiled in this run (vkGetPipelineCacheData is host-side and still valid on
                // a lost device). Done after the log fsync: a driver crash here must not cost the log.
                bool idle = false;
                if (!g_debug_opts.pipeline_cache_path.empty() && g_cache_save_busy.compare_exchange_strong(idle, true)) {
                    g_vk->save_pipeline_cache(g_debug_opts.pipeline_cache_path);
                    flush_log();
                    if (log_fd >= 0) ::fsync(log_fd);
                }
                _exit(75);
            }
        } else if ((nfail & (nfail - 1)) == 0) {
            CYP_LOGW(kTag, "vkQueueSubmit failed: %d (x%llu)",
                     static_cast<int>(sub_res), static_cast<unsigned long long>(nfail));
        }
    }
    {
        std::vector<VkFence> spare;  // never submitted: reset and reuse (on failure too: they never reached the driver)
        for (size_t i = 0; i < batch.size(); ++i) {
            if (i != fence_owner && batch[i].fence != VK_NULL_HANDLE) spare.push_back(batch[i].fence);
        }
        recycle_fences(g_vk->device(), spare);
    }
    for (size_t i = 0; i < batch.size(); ++i) {
        SubmitBatchEntry& e = batch[i];
        CypMTLCommandBuffer* cb = e.cb;
        // The acquire semaphores of the generated frames go with this submission; their render-done semaphores are
        // retired after their presents (present_after_commit), or here when nothing will present them.
        const bool gen_presented = sub_res == VK_SUCCESS && e.presents;
        for (uint32_t g = 0; g < e.fg_frame.count; ++g) {
            RetiredCmdBatch sems;
            sems.acquire_sem = e.fg_frame.acquire_sem[g];
            sems.acquire_reusable = sub_res == VK_SUCCESS;  // waited on by this submission (R6)
            if (!gen_presented) sems.render_done_sem = e.fg_frame.done_sem[g];
            sems.seq = cb->submit_seq;
            retire_cmd_batch(std::move(sems));
        }
        // A failed submit never signals the fence: complete the command buffer without waiting on it.
        enqueue_completion(cb, sub_res == VK_SUCCESS ? batch_fence : VK_NULL_HANDLE, batch_id);
        RetiredCmdBatch retired;
        retired.cmd = e.cmds.empty() ? VK_NULL_HANDLE : e.cmds.back();
        retired.acquire_sem = e.acquire_sem;
        retired.acquire_reusable = sub_res == VK_SUCCESS;  // waited on by this submission or its first chunk (R6)
        // The present's wait semaphore is retired by present_after_commit once vkQueuePresentKHR was called: the fence
        // can signal (and reap_completed_cmds run on another thread) before that.
        retired.render_done_sem = e.presents ? VK_NULL_HANDLE : e.render_done_sem;
        retired.fence = (i == fence_owner) ? e.fence : VK_NULL_HANDLE;
        retired.seq = cb->submit_seq;
        retired.rps = std::move(e.owned.rps);
        retired.fbs = std::move(e.owned.fbs);
        retired.pool = e.owned.pool;
        if (e.cmds.size() > 1) retired.prior_cmds.assign(e.cmds.begin(), e.cmds.end() - 1);
        retired.secondaries = std::move(e.owned.secondaries);
        retire_cmd_batch(std::move(retired));
        objc::release_object(cb);  // the enqueue-time retain (enqueue_completion holds its own now; last use of cb)
    }
    return sub_res;
}

// The rest of the g_submit_mtx section of a commit whose recording has ended (vkEndCommandBuffer done).
// 0.1.303: the submission itself is deferred into the submit batch (submit_batch_flush_locked, above): this function
// only queues the entry, and flushes when the entry presents, signals a shared event, or fills the batch. The
// completion hand-over, retirement and the present then happen in the flush, in submission order. A pending batch
// never holds a presenting entry (a presenting commit flushes here, synchronously), so `pp` is filled here, from
// this entry's own data, only when this commit flushed.
void cb_submit_locked(CypMTLCommandBuffer* cb, PendingPresent& pp, fg_present::Frame& fg_frame)
    CYP_REQUIRES(g_submit_mtx) {
    {
        std::lock_guard init_lock(g_init_mtx);
        flush_init_locked(cb->submit_seq);  // texture init/uploads recorded since the last commit go first in queue order
    }
    // The buffer's earlier chunks, pool and parallel sub-encoders (recording of `cb` has ended: nothing adds to them).
    CmdOwnedHandles owned = take_cmd_handles(cb);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    trace_submit(cb, g_present_count.load(std::memory_order_relaxed));
    gpu_timing_note_submit(cb->submit_seq);
    // The semaphores the main submission signals, taken before the queue lock (R6: from the free list when it has one).
    VkSemaphore new_done = VK_NULL_HANDLE;
    VkSemaphore new_gen[fg_present::kMaxGen]{};
    if (cb->pending_present && cb->render_done_sem == VK_NULL_HANDLE) new_done = acquire_semaphore(g_vk->device());
    for (uint32_t g = 0; g < fg_frame.count; ++g) new_gen[g] = acquire_semaphore(g_vk->device());
    if (cb->pending_present && cb->render_done_sem == VK_NULL_HANDLE) {
        cb->render_done_sem = new_done;
        new_done = VK_NULL_HANDLE;
    }
    for (uint32_t g = 0; g < fg_frame.count; ++g) {
        fg_frame.done_sem[g] = new_gen[g];
        new_gen[g] = VK_NULL_HANDLE;
    }
    if (new_done != VK_NULL_HANDLE) {  // already had a render-done semaphore: never signalled, reusable
        std::vector<VkSemaphore> unused{new_done};
        recycle_semaphores(g_vk->device(), unused);
    }
    // The present's gate (CbSyncInfo::keep, until the command buffer completed): read before the flush moves the
    // entry to the completion thread; the gate takes its own references, because the values may come after it.
    // (Empty for a non-presenting commit: retain is then a no-op.)
    PresentGate gate;
    if (cb->pending_present) {
        std::lock_guard lock(g_cbsync_mtx);
        auto it = g_cbsync.find(cb);
        if (it != g_cbsync.end()) gate = it->second.gate;
    }
    present_gate::retain(gate);
    SubmitBatchEntry e;
    e.cb = cb;
    e.cmds = std::move(owned.prior_cmds);
    e.cmds.push_back(cb->cmd);
    if (cb->acquire_sem != VK_NULL_HANDLE) {
        e.wait_sems[e.n_wait] = cb->acquire_sem;
        e.wait_stages[e.n_wait++] = wait_stage;
    }
    for (uint32_t g = 0; g < fg_frame.count; ++g) {
        e.wait_sems[e.n_wait] = fg_frame.acquire_sem[g];
        e.wait_stages[e.n_wait++] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    }
    if (cb->pending_present) e.signal_sems[e.n_signal++] = cb->render_done_sem;
    for (uint32_t g = 0; g < fg_frame.count; ++g) e.signal_sems[e.n_signal++] = fg_frame.done_sem[g];
    e.fence = cb->fence;
    e.acquire_sem = cb->acquire_sem;
    e.render_done_sem = cb->render_done_sem;
    e.fg_frame = fg_frame;
    e.owned = std::move(owned);
    e.presents = cb->pending_present != nullptr;
    // The command buffer is handed to the completion thread only at the flush: retain it until then (the flush
    // releases this after enqueue_completion took its own reference).
    objc::retain_object(cb);
    cb->cmd = VK_NULL_HANDLE;
    cb->pool = VK_NULL_HANDLE;  // owned by the entry now
    cb->acquire_sem = VK_NULL_HANDLE;
    cb->render_done_sem = VK_NULL_HANDLE;
    cb->fence = VK_NULL_HANDLE;
    // A shared-event signal in this command buffer must reach the CPU promptly: a later wait for its value (or a
    // listener) can only fire once the completion thread applied it, which needs the submission on the queue.
    bool has_signals = false;
    {
        std::lock_guard slock(g_cbsync_mtx);
        auto it = g_cbsync.find(cb);
        has_signals = it != g_cbsync.end() && !it->second.signals.empty();
    }
    const bool flush_now = e.presents || has_signals || g_submit_batch.size() + 1 >= kSubmitBatchCap;
    const VkSemaphore done_sem = e.render_done_sem;
    const bool presents = e.presents;
    g_submit_batch.push_back(std::move(e));
    if (!flush_now) return;
    const VkResult sub_res = submit_batch_flush_locked();
    if (!presents) return;
    pp.active = true;
    pp.image_index = cb->pending_present->image_index;
    pp.swap_gen = cb->pending_present->swap_gen;
    pp.wait_sem = done_sem;
    pp.submit_seq = cb->submit_seq;
    pp.gate = gate;
    // A failed submit signals nothing: its generated frames are not presented (the device is lost anyway).
    if (sub_res == VK_SUCCESS) {
        pp.gen_count = fg_frame.count;
        for (uint32_t g = 0; g < fg_frame.count; ++g) {
            pp.gen_image[g] = fg_frame.image_index[g];
            pp.gen_sem[g] = fg_frame.done_sem[g];
        }
    }
}

// One vkQueuePresentKHR: swapchain image `image_index` (acquired from swapchain generation `swap_gen`) after
// `wait_sem`, which is then retired with submission `submit_seq`. No lock held by the caller.
//
// `gpu_done`: submission `submit_seq` is known to have completed, so the present waits on no semaphore. On Turnip a
// present with wait semaphores makes the driver submit once more and export a sync fd for the compositor
// (vk_common_QueueSignalReleaseImageANDROID in Mesa's vk_android.c); without any it returns at once with fence -1.
// The pacer of the game's frame generation measured 8-11 ms on average inside that call (0.1.155, log 005644) with
// the GPU work of the frame already finished, all of it holding the queue lock. The semaphore, signalled and never
// waited, is still retired: it is destroyed (never reused) once the submission completed.
// `desired_present_ns`: VK_GOOGLE_display_timing target time (CLOCK_MONOTONIC ns) for this present, or 0
// for no desired time. Only FG-paced presents pass one; a desired time in the past means "at the next
// opportunity", so a slot the pacer was cut short of is passed as 0, never as a stale target.
bool present_image_now(uint32_t image_index, uint64_t swap_gen, VkSemaphore wait_sem, uint64_t submit_seq,
                       bool gpu_done = false, int64_t desired_present_ns = 0) {
    bool ok = false;
    {
        std::lock_guard slock(g_swapchain_op_mtx);  // against an acquire on another thread (frame generation)
        std::lock_guard qlock(g_vk->queue_mutex());
        if (swap_gen == g_swapchain_gen.load(std::memory_order_relaxed)) {
            ok = g_vk->present(image_index, gpu_done ? VK_NULL_HANDLE : wait_sem, nullptr, desired_present_ns);
        } else {
            static std::atomic<uint32_t> s_stale{0};
            if (s_stale.fetch_add(1, std::memory_order_relaxed) < 8) {
                CYP_LOGW(kTag, "Present skipped: drawable image %u was acquired from a swapchain replaced since",
                         image_index);
            }
        }
    }
    if (wait_sem != VK_NULL_HANDLE) {
        RetiredCmdBatch sem_only;
        sem_only.render_done_sem = wait_sem;
        sem_only.seq = submit_seq;
        // Destroyed, never reused (R6 recycles acquire semaphores only): without VK_EXT_swapchain_maintenance1 nothing
        // in the API says when a present's wait on it has finished (a later submission's fence does not cover a
        // present), and the common present waits on none (gpu_done), so it stays signalled.
        LegacyExclusive legacy(kExPresentRetire);  // g_cmd_book_mtx is enough since 2026-11-30
        retire_cmd_batch(std::move(sem_only));
    }
    return ok;
}

// Pacing of the game's own frame generation (game_fg above). Every present goes through the pacer thread, which
// first waits (no lock held) until the GPU finished the presenting command buffer, then until half a game frame period
// has passed since the previous present went out, and only then calls vkQueuePresentKHR. The slot counts from the
// previous present's real time rather than from the commit: Turnip's vkQueuePresentKHR waits for the GPU (holding
// the queue lock meanwhile), so a frame the GPU finished late used to leave late and its pair partner on time, and
// the two then reached the display close together (0.1.154: pacer up to 33 ms behind, 3-6% of the intervals under a
// quarter of the frame period). A present does not wait when two more queued frames are finished on the GPU too:
// then the pacer is behind (the measured period is too long), and waiting would only add latency. Since the frame is finished by then, the present
// waits on no semaphore (present_image_now, gpu_done): with one, Turnip's present itself took 8-11 ms (0.1.155).
namespace game_fg_pacing {

constexpr int64_t kGpuWaitMaxNs = 100'000'000;  // a GPU that takes longer (device lost, loading) is not waited for

std::mutex g_mtx;
int64_t g_last_present_ns CYP_GUARDED_BY(g_mtx) = 0;  // when the previous game-fg present went out
// Statistics for the "Game frame generation pacing" line, filled by the pacer thread.
int64_t g_win_start_ns CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_presents CYP_GUARDED_BY(g_mtx) = 0, g_intervals CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_bunched CYP_GUARDED_BY(g_mtx) = 0, g_backlog CYP_GUARDED_BY(g_mtx) = 0, g_slot_waits CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_gpu_timeouts CYP_GUARDED_BY(g_mtx) = 0;
double g_interval_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_interval_min_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_interval_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_gpu_wait_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_gpu_wait_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_slot_wait_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_slot_wait_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_call_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_call_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_latency_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_latency_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
int64_t g_step_ns CYP_GUARDED_BY(g_mtx) = 0;

// Blocks until submission `seq` completed on the GPU or `max_ns` passed. Returns false on the timeout.
bool wait_gpu(uint64_t seq, int64_t max_ns) {
    if (g_completed_seq.load(std::memory_order_acquire) >= seq) return true;
    std::unique_lock lock(g_cq_mtx);
    return g_done_cv.wait_for(lock, std::chrono::nanoseconds(max_ns),
                              [seq] { return g_completed_seq.load(std::memory_order_acquire) >= seq; });
}

uint64_t g_shortened CYP_GUARDED_BY(g_mtx) = 0;
// Presents that went out with a VK_GOOGLE_display_timing desired time (FG-paced only; counted for the log).
uint64_t g_desired CYP_GUARDED_BY(g_mtx) = 0;

// A present went out with a desired time attached (call sites: present_paced and the LSFG branch below).
void note_desired() {
    std::lock_guard lk(g_mtx);
    ++g_desired;
}

// Intervals split by the present that ends them (generated / real frame of the pair), and how many of all intervals
// lie outside 0.6-1.4 steps: the evenness the eye sees while the camera turns.
double g_iv_sum_ms[2] CYP_GUARDED_BY(g_mtx) = {0.0, 0.0}, g_iv_min_ms[2] CYP_GUARDED_BY(g_mtx) = {0.0, 0.0};
double g_iv_max_ms[2] CYP_GUARDED_BY(g_mtx) = {0.0, 0.0};
uint64_t g_iv_n[2] CYP_GUARDED_BY(g_mtx) = {0, 0};
uint64_t g_uneven CYP_GUARDED_BY(g_mtx) = 0;

// When a present whose frame was ready at `ready` may go out: `step` after the previous one, or at once.
// `shortened`: the step was cut to catch up (counted for the log).
int64_t slot(int64_t ready, int64_t step, bool backlog, bool shortened, int64_t nominal) {
    std::lock_guard lk(g_mtx);
    g_step_ns = nominal;  // the frame's step (not the shortened or 3/4 hold): what the interval statistics compare with
    if (backlog) ++g_backlog;
    if (shortened) ++g_shortened;
    if (backlog || step <= 0 || g_last_present_ns == 0 || ready - g_last_present_ns > game_fg::kActiveWindowNs) {
        return ready;
    }
    return std::max(ready, g_last_present_ns + step);
}

// One game-fg present: committed at `commit`, GPU done after `gpu_ns` of waiting, slot waited `slot_ns`, the present
// call made at `at` took `call_ns`.
void note_present(int64_t commit, int64_t gpu_ns, bool gpu_timeout, int64_t slot_ns, int64_t at, int64_t call_ns,
                  bool gen) {
    std::lock_guard lk(g_mtx);
    if (g_win_start_ns == 0) g_win_start_ns = at;
    ++g_presents;
    if (gpu_timeout) ++g_gpu_timeouts;
    if (slot_ns > 0) ++g_slot_waits;
    auto acc = [](double& sum, double& mx, int64_t ns) {
        const double ms = static_cast<double>(ns) / 1e6;
        sum += ms;
        mx = std::max(mx, ms);
    };
    acc(g_gpu_wait_sum_ms, g_gpu_wait_max_ms, gpu_ns);
    acc(g_slot_wait_sum_ms, g_slot_wait_max_ms, slot_ns);
    acc(g_call_sum_ms, g_call_max_ms, call_ns);
    acc(g_latency_sum_ms, g_latency_max_ms, at + call_ns - commit);
    if (g_last_present_ns != 0 && at - g_last_present_ns < game_fg::kActiveWindowNs) {
        const double ms = static_cast<double>(at - g_last_present_ns) / 1e6;
        g_interval_sum_ms += ms;
        g_interval_min_ms = g_intervals ? std::min(g_interval_min_ms, ms) : ms;
        g_interval_max_ms = std::max(g_interval_max_ms, ms);
        ++g_intervals;
        // Two presents closer than half a step reach the display on consecutive refreshes: what pacing is against.
        if (g_step_ns > 0 && at - g_last_present_ns < g_step_ns / 2) ++g_bunched;
        const int k = gen ? 0 : 1;
        g_iv_sum_ms[k] += ms;
        g_iv_min_ms[k] = g_iv_n[k] ? std::min(g_iv_min_ms[k], ms) : ms;
        g_iv_max_ms[k] = std::max(g_iv_max_ms[k], ms);
        ++g_iv_n[k];
        const double step_ms = static_cast<double>(g_step_ns) / 1e6;
        if (step_ms > 0.0 && (ms < 0.6 * step_ms || ms > 1.4 * step_ms)) ++g_uneven;
    }
    g_last_present_ns = at;
    if (at - g_win_start_ns < 10'000'000'000LL) return;
    const double win_s = static_cast<double>(at - g_win_start_ns) / 1e9;
    const double n = static_cast<double>(std::max<uint64_t>(1, g_presents));
    const int64_t dt_n = game_fg::g_dt_count.exchange(0, std::memory_order_relaxed);
    const int64_t dt_sum = game_fg::g_dt_sum_ns.exchange(0, std::memory_order_relaxed);
    const double dt_avg_ms = dt_n > 0 ? static_cast<double>(dt_sum) / static_cast<double>(dt_n) / 1e6 : 0.0;
    CYP_LOGI(kTag, "Game frame generation pacing %.1fs: %llu presents (%.1f per s), game frame %.1f ms, step %.1f ms | "
             "interval avg %.1f min %.1f max %.1f ms, closer than half a step %llu | wait for the GPU avg %.1f max %.1f "
             "ms (%llu over %.0f ms), for the slot avg %.1f max %.1f ms (%llu waited) | present call avg %.2f max %.1f ms "
             "| commit to present avg %.1f max %.1f ms | step shortened to catch up %llu, sent at once (two game frames "
             "behind) %llu | before the generated frame avg %.1f min %.1f max %.1f ms, before the real one avg %.1f min "
             "%.1f max %.1f ms, outside 0.6-1.4 steps %llu of %llu | game time step avg %.1f ms | presents beyond the pair %llu, "
             "encodes without a present %llu | desired time on %llu presents",
             win_s, static_cast<unsigned long long>(g_presents), static_cast<double>(g_presents) / win_s,
             static_cast<double>(game_fg::period_ns()) / 1e6, static_cast<double>(g_step_ns) / 1e6,
             g_intervals ? g_interval_sum_ms / static_cast<double>(g_intervals) : 0.0, g_interval_min_ms,
             g_interval_max_ms, static_cast<unsigned long long>(g_bunched), g_gpu_wait_sum_ms / n, g_gpu_wait_max_ms,
             static_cast<unsigned long long>(g_gpu_timeouts), static_cast<double>(kGpuWaitMaxNs) / 1e6,
             g_slot_wait_sum_ms / n, g_slot_wait_max_ms, static_cast<unsigned long long>(g_slot_waits),
             g_call_sum_ms / n, g_call_max_ms, g_latency_sum_ms / n, g_latency_max_ms,
             static_cast<unsigned long long>(g_shortened), static_cast<unsigned long long>(g_backlog),
             g_iv_n[0] ? g_iv_sum_ms[0] / static_cast<double>(g_iv_n[0]) : 0.0, g_iv_min_ms[0], g_iv_max_ms[0],
             g_iv_n[1] ? g_iv_sum_ms[1] / static_cast<double>(g_iv_n[1]) : 0.0, g_iv_min_ms[1], g_iv_max_ms[1],
             static_cast<unsigned long long>(g_uneven), static_cast<unsigned long long>(g_intervals), dt_avg_ms,
             static_cast<unsigned long long>(game_fg::g_extra_presents.exchange(0, std::memory_order_relaxed)),
             static_cast<unsigned long long>(game_fg::g_unpresented.exchange(0, std::memory_order_relaxed)),
             static_cast<unsigned long long>(g_desired));
    g_win_start_ns = at;
    for (int k = 0; k < 2; ++k) {
        g_iv_sum_ms[k] = g_iv_min_ms[k] = g_iv_max_ms[k] = 0.0;
        g_iv_n[k] = 0;
    }
    g_uneven = 0;
    g_presents = g_intervals = g_bunched = g_backlog = g_slot_waits = g_gpu_timeouts = g_shortened = g_desired = 0;
    g_interval_sum_ms = g_interval_min_ms = g_interval_max_ms = 0.0;
    g_gpu_wait_sum_ms = g_gpu_wait_max_ms = g_slot_wait_sum_ms = g_slot_wait_max_ms = 0.0;
    g_call_sum_ms = g_call_max_ms = g_latency_sum_ms = g_latency_max_ms = 0.0;
}

}  // namespace game_fg_pacing

// Every ordinary present (no frame generation) since 0.1.161: the pacer thread waits, holding no lock, until the GPU
// finished the frame, then presents it without a semaphore; the committing thread meanwhile waits only until the GPU
// finished the frame before (in_flight), so the game records frame N+1 while the GPU renders frame N.
// History: until 0.1.156 the commit called vkQueuePresentKHR right away with the render-done semaphore, and Turnip's
// present then submitted once more behind all the queued GPU work while holding the queue lock that every commit needs
// (audit 3, B1: commits waited 2-5 ms a frame for it, up to 50 ms at once). 0.1.158 handed the present to the pacer
// with no wait at all: the game ran 3-4 frames ahead (input lag). 0.1.159-0.1.160 waited for the frame's own GPU
// work: CPU and GPU took turns, the GPU was busy 56-86% instead of 97-100% and the world ran at 9-11 fps instead of
// 15-20 (log 012555). "Present 10s" log line.
namespace plain_present_stats {

std::mutex g_mtx;
int64_t g_win_start_ns CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_presents CYP_GUARDED_BY(g_mtx) = 0, g_gpu_timeouts CYP_GUARDED_BY(g_mtx) = 0;
double g_gpu_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_gpu_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_call_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_call_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_lat_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_lat_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
uint64_t g_waits CYP_GUARDED_BY(g_mtx) = 0;
double g_wait_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_wait_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
// Intervals between presents (0.1.242): two presents closer than kCloseNs reach the display on consecutive refreshes,
// which is what the game's frame generation pacing (present gate) is against.
constexpr int64_t kCloseNs = 6'000'000;
int64_t g_last_at CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_intervals CYP_GUARDED_BY(g_mtx) = 0, g_close CYP_GUARDED_BY(g_mtx) = 0;
double g_iv_min_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_iv_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;

// The committing thread waited `ns` for the previous frame's GPU work.
void note_wait(int64_t ns) {
    std::lock_guard lk(g_mtx);
    const double ms = static_cast<double>(ns) / 1e6;
    ++g_waits;
    g_wait_sum_ms += ms;
    g_wait_max_ms = std::max(g_wait_max_ms, ms);
}

void note(int64_t commit, int64_t gpu_ns, bool gpu_timeout, int64_t at, int64_t call_ns) {
    std::lock_guard lk(g_mtx);
    if (g_win_start_ns == 0) g_win_start_ns = at;
    ++g_presents;
    if (gpu_timeout) ++g_gpu_timeouts;
    auto acc = [](double& sum, double& mx, int64_t ns) {
        const double ms = static_cast<double>(ns) / 1e6;
        sum += ms;
        mx = std::max(mx, ms);
    };
    acc(g_gpu_sum_ms, g_gpu_max_ms, gpu_ns);
    acc(g_call_sum_ms, g_call_max_ms, call_ns);
    acc(g_lat_sum_ms, g_lat_max_ms, at + call_ns - commit);
    if (g_last_at != 0 && at - g_last_at < game_fg::kActiveWindowNs) {
        const double ms = static_cast<double>(at - g_last_at) / 1e6;
        g_iv_min_ms = g_intervals ? std::min(g_iv_min_ms, ms) : ms;
        g_iv_max_ms = std::max(g_iv_max_ms, ms);
        ++g_intervals;
        if (at - g_last_at < kCloseNs) ++g_close;
    }
    g_last_at = at;
    if (at - g_win_start_ns < 10'000'000'000LL) return;
    const double n = static_cast<double>(g_presents);
    CYP_LOGI(kTag, "Present %.1fs: %llu presents after the GPU finished, without a semaphore | wait for the GPU (from commit) avg %.1f "
             "max %.1f ms (%llu over %.0f ms, presented with the semaphore) | present call avg %.2f max %.1f ms | "
             "commit to present avg %.1f max %.1f ms | the game waited for the frame before avg %.1f max %.1f ms | "
             "interval min %.1f max %.1f ms, under %.0f ms %llu of %llu%s%s",
             static_cast<double>(at - g_win_start_ns) / 1e9, static_cast<unsigned long long>(g_presents),
             g_gpu_sum_ms / n, g_gpu_max_ms, static_cast<unsigned long long>(g_gpu_timeouts),
             static_cast<double>(game_fg_pacing::kGpuWaitMaxNs) / 1e6, g_call_sum_ms / n, g_call_max_ms,
             g_lat_sum_ms / n, g_lat_max_ms, g_waits ? g_wait_sum_ms / static_cast<double>(g_waits) : 0.0,
             g_wait_max_ms, g_iv_min_ms, g_iv_max_ms, static_cast<double>(kCloseNs) / 1e6,
             static_cast<unsigned long long>(g_close), static_cast<unsigned long long>(g_intervals),
             present_gate::take_stats().c_str(), low_latency::take_stats().c_str());
    g_win_start_ns = at;
    g_intervals = g_close = 0;
    g_iv_min_ms = g_iv_max_ms = 0.0;
    g_presents = g_gpu_timeouts = g_waits = 0;
    g_gpu_sum_ms = g_gpu_max_ms = g_call_sum_ms = g_call_max_ms = g_lat_sum_ms = g_lat_max_ms = 0.0;
    g_wait_sum_ms = g_wait_max_ms = 0.0;
}

}  // namespace plain_present_stats

// The present thread. Frame generation pacing: the generated frame lies between the previous game frame and this
// one, so it is shown first and the real frame a fraction of the frame period later; presenting both at once would put
// them on consecutive refreshes (8 ms apart on a 120 Hz panel) followed by a long hold, which looks worse than no
// generation. The swapchain is FIFO and the committing thread must not sleep, so the delayed presents are handed to
// one thread that sleeps until each is due. flush() (before the next frame's presents) keeps presents in order.
// The game's own frame generation goes through it too (game_fg_pacing).
namespace fg_pacer {

struct Item {
    uint32_t image_index = 0;
    uint64_t swap_gen = 0;
    VkSemaphore wait_sem = VK_NULL_HANDLE;
    uint64_t submit_seq = 0;
    int64_t due_ns = 0;  // mono_now_ns() time; for game_fg the commit time
    bool game_fg = false;   // a present of the game's own frame generation (game_fg_pacing)
    bool plain = false;     // an ordinary present: as soon as the GPU finished it, without a semaphore
    bool fg_gen = false;    // game_fg: the generated frame of the pair (the game presents it before the real one)
    int64_t step_ns = 0;    // game_fg: half the game's time step of the frame at commit
    uint64_t frame = 0;     // game_fg: the game frame (game_fg::current_frame) whose pair this present belongs to
    PresentGate gate;       // plain: event values to wait for after the GPU (present_gate::hold releases the events)
};
// Checked by -Wthread-safety (core/thread_annotations.hpp): every access below must hold g_mtx. The predicates of
// the condition-variable waits run with it held, which a lambda cannot declare.
std::mutex g_mtx;
std::condition_variable g_cv, g_idle_cv;
std::deque<Item> g_items CYP_GUARDED_BY(g_mtx);
bool g_started CYP_GUARDED_BY(g_mtx) = false;
bool g_flush CYP_GUARDED_BY(g_mtx) = false;
bool g_busy CYP_GUARDED_BY(g_mtx) = false;

CYP_NO_THREAD_SAFETY_ANALYSIS void present_paced(UniqueLock& lk, const Item& it, int64_t step_ns);

void thread_main() {
    pthread_setname_np(pthread_self(), "cyp-fg-pacer");
    cyport::darwin::apply_runtime_thread_policy("present");  // docs/runtime-audit.md D4
    UniqueLock lk(g_mtx);
    for (;;) {
        g_cv.wait(lk.std_lock(), []() CYP_NO_THREAD_SAFETY_ANALYSIS { return !g_items.empty(); });
        const int64_t due = g_items.front().due_ns;
        const int64_t now = mono_now_ns();
        if (!g_flush && due > now) {
            g_cv.wait_for(lk.std_lock(), std::chrono::nanoseconds(due - now),
                          []() CYP_NO_THREAD_SAFETY_ANALYSIS { return g_flush; });
        }
        const Item it = g_items.front();
        g_items.pop_front();
        // Whether a flush cut the wait for this item's slot short: a present cut short goes out with no
        // desired time (0 = next opportunity), never with the stale slot time it never reached.
        const bool cut_short = g_flush;
        g_busy = true;
        lk.unlock();
        if (it.plain) {
            const bool gpu_ok = game_fg_pacing::wait_gpu(it.submit_seq, game_fg_pacing::kGpuWaitMaxNs);
            const int64_t gpu_done = mono_now_ns();
            present_gate::hold(it.gate);  // the game's own pacing (FSR 3 frame generation): see PresentGate
            const int64_t at = mono_now_ns();
            present_image_now(it.image_index, it.swap_gen, it.wait_sem, it.submit_seq, /*gpu_done=*/gpu_ok);
            plain_present_stats::note(it.due_ns, gpu_done - it.due_ns, !gpu_ok, at, mono_now_ns() - at);
        } else if (!it.game_fg) {
            // LSFG generated presents only: spaced by due_ns at the top of this loop, and the same slot time
            // is handed to the driver as the desired present time so the image is held until the slot even if
            // the queue drains early. Plain presents above are untouched (no desired time).
            const int64_t desired = cut_short ? 0 : it.due_ns;
            present_image_now(it.image_index, it.swap_gen, it.wait_sem, it.submit_seq, /*gpu_done=*/false, desired);
            if (desired != 0) game_fg_pacing::note_desired();
        } else {
            // The game presents the generated frame (between the previous and the current real frame) first and the
            // real one after it; both go out in that order. (0.1.162-0.1.234 the extrapolation mode reordered the pair
            // here and showed the real frame at the game's clock; removed in 0.1.235.)
            present_paced(lk, it, it.step_ns);
        }
        lk.lock();
        g_busy = false;
        if (g_items.empty()) {
            g_flush = false;
            g_idle_cv.notify_all();
        }
    }
}

// One game-fg present (called unlocked, returns unlocked): the frame must be finished on the GPU first (then
// vkQueuePresentKHR does not wait for it with the queue lock held), and then go out no sooner than `step_ns` after
// the previous present.
CYP_NO_THREAD_SAFETY_ANALYSIS void present_paced(UniqueLock& lk, const Item& it, int64_t step_ns) {
    const int64_t t0 = mono_now_ns();
    const bool gpu_ok = game_fg_pacing::wait_gpu(it.submit_seq, game_fg_pacing::kGpuWaitMaxNs);
    const int64_t ready = mono_now_ns();
    lk.lock();
    // Behind = more presents queued and already finished on the GPU. A queued frame still being rendered is the normal
    // state when the GPU is the bottleneck (the CPU commits a frame ahead), and the pair partner of this present
    // finishes right after it (its command buffer only composites): neither is a backlog. 0.1.156 counted any two
    // queued presents as one and sent 80% of them at once. A game frame behind (the next pair finished too) shortens
    // the step, so the pacer catches up over a few presents; until 0.1.160 that sent the present at once, and two
    // frames reached the display together (37 of 298 in log 012555, seen as the picture "tearing" while the camera
    // turned). Two game frames behind still sends at once.
    const uint64_t done_seq = g_completed_seq.load(std::memory_order_acquire);
    const bool backlog = g_flush || (g_items.size() >= 4 && done_seq >= g_items[3].submit_seq);
    const bool behind = !backlog && g_items.size() >= 2 && done_seq >= g_items[1].submit_seq;
    const int64_t step = behind ? step_ns * 3 / 5 : step_ns;
    const int64_t target = game_fg_pacing::slot(ready, step, backlog, behind, it.step_ns);
    // Whether a flush cut the wait for the slot short: only a present that actually waited until its slot
    // carries that slot as the desired present time. A desired time in the past is "next opportunity", so
    // passing `target` when no wait was needed (target <= ready) is harmless.
    bool cut_short = false;
    if (target > ready) {
        g_cv.wait_for(lk.std_lock(), std::chrono::nanoseconds(target - ready),
                      []() CYP_NO_THREAD_SAFETY_ANALYSIS { return g_flush; });
        cut_short = g_flush;
    }
    lk.unlock();
    const int64_t at = mono_now_ns();
    const int64_t desired = cut_short ? 0 : target;
    present_image_now(it.image_index, it.swap_gen, it.wait_sem, it.submit_seq, /*gpu_done=*/gpu_ok, desired);
    if (desired != 0) game_fg_pacing::note_desired();
    const int64_t done = mono_now_ns();
    game_fg_pacing::note_present(it.due_ns, ready - t0, !gpu_ok, at - ready, at, done - at, it.fg_gen);
    if (it.frame) game_fg::note_shown(it.frame, it.fg_gen, at);
}

void enqueue(const Item& it) {
    std::lock_guard lk(g_mtx);
    if (!g_started) {
        g_started = true;
        std::thread(thread_main).detach();
    }
    g_items.push_back(it);
    g_cv.notify_all();
}

// Presents everything still waiting, now, and returns when it is out.
void flush() {
    UniqueLock lk(g_mtx);
    if (!g_started || (g_items.empty() && !g_busy)) return;
    g_flush = true;
    g_cv.notify_all();
    g_idle_cv.wait(lk.std_lock(), []() CYP_NO_THREAD_SAFETY_ANALYSIS { return g_items.empty() && !g_busy; });
    g_flush = false;
}

}  // namespace fg_pacer

// How far the game may run ahead of the GPU: the committing thread of a present waits until the GPU finished the
// present `back` presents before it (one frame: the CPU records frame N+1 while the GPU renders frame N). Without a
// limit the game ran 3-4 frames ahead (0.1.158, input lag); waiting for the frame's own work made CPU and GPU take
// turns (0.1.159-0.1.160, 9-11 fps where 15-20 were usual).
namespace in_flight {

std::mutex g_mtx;
uint64_t g_recent[2] CYP_GUARDED_BY(g_mtx) = {0, 0};  // submissions of the last two presents, newest first

// Records the submission of this present; returns the one to wait for (0 = none yet).
uint64_t push(uint64_t seq, int back) {
    std::lock_guard lk(g_mtx);
    const uint64_t r = back <= 1 ? g_recent[0] : g_recent[1];
    g_recent[1] = g_recent[0];
    g_recent[0] = seq;
    return r;
}

// Blocks (no lock held) until submission `seq` completed; returns how long it waited.
int64_t wait(uint64_t seq) {
    if (seq == 0) return 0;
    const int64_t t0 = mono_now_ns();
    game_fg_pacing::wait_gpu(seq, game_fg_pacing::kGpuWaitMaxNs);
    const int64_t t1 = mono_now_ns();
    stage0::note_pace(stage0::kPaceInFlight, t0, t1);
    return t1 - t0;
}

}  // namespace in_flight

void present_after_commit(const PendingPresent& pp) {
    bool ok = false;
    const int64_t commit_ns = mono_now_ns();
    if (pp.gen_count == 0 && game_fg::active(commit_ns)) {
        // The game's own frame generation: in order through the pacer, which shows it once the GPU finished it and
        // half the game's time step after the previous present (game_fg_pacing).
        fg_pacer::Item it{pp.image_index, pp.swap_gen, pp.wait_sem, pp.submit_seq, commit_ns};
        it.game_fg = true;
        // The game's MetalFX frame interpolation goes through the same present loop and event waits; game_fg_pacing
        // already spaces these presents (verified 0.1.168), so the gate is not held on top of it.
        if (pp.gate.n) {
            present_gate::g_not_held.fetch_add(1, std::memory_order_relaxed);
            present_gate::release(pp.gate);
        }
        game_fg::g_gen_pending.store(false, std::memory_order_relaxed);
        const int pair_pos = game_fg::g_pair_pos.fetch_add(1, std::memory_order_relaxed);
        it.fg_gen = pair_pos == 0;
        it.step_ns = game_fg::present_step_ns();
        it.frame = pair_pos <= 1 ? game_fg::current_frame() : 0;  // an extra present is shown on its own
        if (pair_pos > 1) game_fg::g_extra_presents.fetch_add(1, std::memory_order_relaxed);
        fg_pacer::enqueue(it);
        ok = true;  // the result comes later, on the pacer thread
        // One game frame in flight: two presents per game frame, so the one two presents back (in_flight).
        in_flight::wait(in_flight::push(pp.submit_seq, 2));
        static std::atomic<uint64_t> s_paced{0};
        const uint64_t n = s_paced.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1) {
            CYP_LOGI(kTag, "Game frame generation: presents are paced from now on, half a game frame apart (game frame "
                     "%.1f ms so far)", static_cast<double>(game_fg::period_ns()) / 1e6);
        }
    } else if (pp.gen_count == 0) {
        // Ordinary present (plain_present_stats): the pacer thread presents it, in order after anything still queued
        // there, as soon as the GPU finished it, without a semaphore; this thread waits for the frame before
        // (in_flight), so the game stays at most one frame ahead of the GPU.
        fg_pacer::Item it{pp.image_index, pp.swap_gen, pp.wait_sem, pp.submit_seq, commit_ns};
        it.plain = true;
        it.gate = pp.gate;  // the pacer thread holds the present for it and releases the events
        fg_pacer::enqueue(it);
        ok = true;  // the result comes later, on the pacer thread
        const uint64_t prev = in_flight::push(pp.submit_seq, 1);
        plain_present_stats::note_wait(in_flight::wait(prev));
        // ... and starts its next frame no earlier than the GPU can begin it (low_latency).
        const int64_t delay = low_latency::frame_start_delay(prev);
        if (delay > 0) {
            const int64_t t0 = mono_now_ns();
            std::this_thread::sleep_for(std::chrono::nanoseconds(delay));
            stage0::note_pace(stage0::kPaceLowLatency, t0, mono_now_ns());
        }
    } else {
        present_gate::release(pp.gate);  // our own frame generation (LSFG) presents on its own schedule
        fg_pacer::flush();
        in_flight::push(pp.submit_seq, 1);
        // The game's frame period as measured (smoothed; a gap over 250 ms starts it again): the generated frames
        // and the real one are spread evenly over it.
        static std::mutex s_period_mtx;
        static int64_t s_last_ns = 0;
        static double s_period_ns = 0.0;
        int64_t step_ns = 0;
        double period_ns = 0.0;
        const int64_t now = mono_now_ns();
        {
            std::lock_guard plock(s_period_mtx);
            if (s_last_ns != 0) {
                const double dt = static_cast<double>(now - s_last_ns);
                if (dt > 250e6) {
                    s_period_ns = 0.0;
                } else if (dt > 2e6) {
                    s_period_ns = s_period_ns > 0.0 ? s_period_ns + (dt - s_period_ns) * 0.1 : dt;
                }
            }
            s_last_ns = now;
            period_ns = s_period_ns;
            step_ns = static_cast<int64_t>(period_ns / static_cast<double>(pp.gen_count + 1));
        }
        // `ok` (the "Present #N ok=" log line) is the first generated frame's result: the frame itself goes out later.
        ok = present_image_now(pp.gen_image[0], pp.swap_gen, pp.gen_sem[0], pp.submit_seq);
        for (uint32_t g = 1; g < pp.gen_count; ++g) {
            fg_pacer::enqueue({pp.gen_image[g], pp.swap_gen, pp.gen_sem[g], pp.submit_seq, now + step_ns * g});
        }
        fg_pacer::enqueue({pp.image_index, pp.swap_gen, pp.wait_sem, pp.submit_seq, now + step_ns * pp.gen_count});
        static std::atomic<uint64_t> s_fg_frames{0};
        const uint64_t n = s_fg_frames.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1 || n % 600 == 0) {
            const framegen::Stats fs = framegen::stats();
            CYP_LOGI(kTag, "Frame generation: %u generated frame(s) per game frame, game frame %.1f ms, presents %.1f ms "
                     "apart; totals: %llu generated on %llu game frames, %llu left out (no swapchain image in time)",
                     pp.gen_count, period_ns / 1e6, static_cast<double>(step_ns) / 1e6,
                     static_cast<unsigned long long>(fs.generated), static_cast<unsigned long long>(fs.game_frames),
                     static_cast<unsigned long long>(fs.left_out));
        }
    }
    {
        // The statistics below keep function statics (fps window, log_frame_pacing's snapshot) that g_vk_cmd_mtx used
        // to serialise; presents from two threads at once are rare, but must not tear them.
        static std::mutex s_present_stats_mtx;
        std::lock_guard slock(s_present_stats_mtx);
        uint64_t fnum = g_present_count.fetch_add(1, std::memory_order_relaxed) + 1;
        frame_probe::on_present(fnum, g_total_draw_count.load(std::memory_order_relaxed));
        flash_probe::process();
        static std::atomic<int64_t> last_fps_ns{0};
        static uint64_t last_frames = 0;
        static uint64_t last_draws = 0;
        int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
        int64_t prev_ns = last_fps_ns.load(std::memory_order_relaxed);
        if (prev_ns == 0) {
            last_fps_ns.store(now_ns, std::memory_order_relaxed);
        } else if (now_ns - prev_ns >= 500000000LL) {
            double dt = static_cast<double>(now_ns - prev_ns) * 1e-9;
            uint64_t cur_d = g_total_draw_count.load(std::memory_order_relaxed);
            uint32_t fps10 = static_cast<uint32_t>(std::round(((fnum - last_frames) / dt) * 10.0));
            uint32_t dps = static_cast<uint32_t>(std::round((cur_d - last_draws) / dt));
            g_fps_x10.store(fps10, std::memory_order_relaxed);
            g_draws_per_sec.store(dps, std::memory_order_relaxed);
            last_frames = fnum;
            last_draws = cur_d;
            last_fps_ns.store(now_ns, std::memory_order_relaxed);
        }
        g_last_present_ns.store(now_ns, std::memory_order_relaxed);
        alloc_log::on_present(fnum, vk::VkContext::now_ns());
        vk::perf_hint::on_present(now_ns, g_stat_gpu_busy_ns.load(std::memory_order_relaxed),
                                  g_paced_period_ns.load(std::memory_order_relaxed));
        maybe_save_pipeline_cache();
        log_frame_pacing(fnum, g_total_draw_count.load(std::memory_order_relaxed));
        skin_stats::maybe_log(now_ns, fnum);
        lrz_stats::maybe_log(now_ns, fnum);
        cs_tg_stats::maybe_log(now_ns, fnum);
        if (!ok || fnum <= 5 || (fnum % 120) == 0) {
            CYP_LOGI(kTag, "Present frame #%llu (idx=%u, ok=%d, fps=%.1f, total_draws=%llu, swap_draws=%llu)",
                     static_cast<unsigned long long>(fnum),
                     pp.image_index, ok ? 1 : 0,
                     static_cast<double>(g_fps_x10.load(std::memory_order_relaxed)) / 10.0,
                     static_cast<unsigned long long>(g_total_draw_count.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(g_swap_draw_count.load(std::memory_order_relaxed)));
            // Shader translation summary, only when new functions were translated since the last one.
            uint64_t shader_total = shader_translation_total();
            if (g_last_logged_shader_total.exchange(shader_total, std::memory_order_relaxed) != shader_total) {
                log_shader_translation_stats();
            }
        }
    }
}
