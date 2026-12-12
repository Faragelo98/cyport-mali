// metal_runtime.cpp, part: MTLHeap placement and the texture memory pool.
// heapmem (placement and aliasing, P6) and texmem (texture memory pool, P10).
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

// --- Metal heaps: placement and aliasing (docs/optimization-audit-4.md, P6) -------------------------
// Up to 0.1.176 every resource made from an MTLHeap had its own VkDeviceMemory and makeAliasable did nothing, so the
// game's aliasing plan cost its full size: in log 204159 (M4) heap resources held 977 MiB against 772 MiB of heaps,
// 220.7 MiB of them in 146 resources the game had made aliasable and kept using (it builds the plan once: all 271
// makeAliasable calls came in the first seconds). Now a resource from an automatic heap (MTLHeapTypeAutomatic) is bound
// into memory blocks that heap owns:
// - blocks of up to kChunk (a smaller heap: its declared size; a larger resource: its own size), allocated when the
//   resource fits none of the heap's blocks of its memory type (the type it would get on its own). A block is
//   usually a slice of a pre-allocated 64 MiB heap slab (vk_context, 0.1.303): one vkAllocateMemory per slab, not
//   one per block, so the redDispatcher threads stop paying up to 133 ms a block while the world streams in
//   (log 221842: the 600 MiB heap held 7,817 blocks, most of them one small resource each). A block the slabs
//   cannot serve (bigger than a slab, or an alignment above 64 KiB) keeps its own allocation, as before;
// - first fit in the block's free list, at the resource's alignment and bufferImageGranularity;
// - makeAliasable enqueues the range on the retirement queue (0.1.303): it returns to the free list only once
//   the GPU passed the work submitted before the call (a RetireTicket today; a timeline value once worker 1's
//   semaphores land). The game orders GPU work on aliased resources itself, and the runtime's barriers are global
//   memory barriers, not per resource, so nothing in the runtime depends on two resources having different memory;
// - a released resource gives its range back when it is destroyed (after its RetireTicket: the GPU is done with it). A
//   block with nothing bound is freed once its heap is gone, or at once when it lies beyond the heap's declared size.
// A new buffer whose range overlaps a resource made aliasable but still alive is not zeroed: the memset / GPU fill
// would land before GPU work still using the old resource (Metal does not clear heap memory either).
// Placement heaps (explicit offsets) and sparse heaps keep one allocation per resource (the game makes neither).
// Placement is on by default below 10 GiB of game memory (configure_metal's low-memory default; the marker file
// cyport_heap_placement also turns it on, the word "off" in it turns even the default off). 0.1.177 / 0.1.178 had
// it on and a run showed garbage on world textures (log 212245, docs/optimization-audit-4.md P6): reused memory
// that was not zeroed. Two safeguards since then: a freed image range is marked dirty and the next texture placed
// over it gets its zero deferred to creation (pending_zero, like the sub-allocated textures: filled in the init
// batch only if replaceRegion copies do not cover the whole texture first) — buffers are not zeroed there, a new
// buffer is zeroed at creation in new_mtl_buffer and zeroing a mapped one here could clobber data the game
// CPU-writes after creation — and aliasing stays off by default: the word "alias" in the marker is what makes
// makeAliasable give memory back to the heap, so no new resource is ever placed over a live aliasable one unless
// the player opts in. The "Heap makeAliasable" / "Heap alias use" lines say what the game aliases with what.
// --- Heap-slab growth serialisation (Task 4, spec item 2) ----------------------------------------
// VkContext::allocate_block's fast path carves a slice from an existing 64 MiB slab, but when every slab of a
// memory type is dry it grows one (grow_heap_slab: a vkAllocateMemory outside heap_slab_mtx_, tens of ms).
// heapmem::place already holds g_mtx, so heap placements cannot race each other — but texmem::make_block runs
// outside g_mtx, so several redDispatcher threads making texture blocks at once each grew their own slab
// (spec frame 579: 5 parallel 64 MiB slab allocs, 207 ms hitch). One mutex around every allocate_block call
// from this file means the second thread finds the slab the first one grew and carves from it instead of
// allocating its own. Lock order: heapmem takes it under g_mtx; texmem takes it with no heap lock held and
// releases it before taking g_init_mtx for the block's fill, so no cycle (nothing takes g_mtx under it).
// The reserve thread's pre-growth (VkContext::heap_slabs_tick, one slab per dry type per tick) is unchanged;
// this only serialises the fallback when a burst outruns it. Counters feed the "Heap memory" line.
std::mutex g_slab_grow_mtx;
std::atomic<uint64_t> g_slab_serial_calls{0}, g_slab_serial_waited{0}, g_slab_serial_wait_ns{0},
    g_slab_serial_hold_ns{0};
std::atomic<uint32_t> g_slab_grow_inflight{0};

bool allocate_block_serialized(VkDeviceSize size, uint32_t mem_type, VkDeviceMemory& mem, VkDeviceSize& base,
                               bool& slab_backed, VkDeviceSize align) {
    const uint32_t inflight = g_slab_grow_inflight.fetch_add(1, std::memory_order_relaxed);
    const int64_t t0 = mono_now_ns();
    bool ok = false;
    {
        std::lock_guard lk(g_slab_grow_mtx);
        const int64_t t1 = mono_now_ns();
        if (inflight > 0) {  // another thread was already inside allocate_block (likely growing a slab)
            g_slab_serial_waited.fetch_add(1, std::memory_order_relaxed);
            g_slab_serial_wait_ns.fetch_add(static_cast<uint64_t>(t1 - t0), std::memory_order_relaxed);
        }
        ok = g_vk->allocate_block(size, mem_type, mem, base, slab_backed, align);
        g_slab_serial_hold_ns.fetch_add(static_cast<uint64_t>(mono_now_ns() - t1), std::memory_order_relaxed);
    }
    g_slab_grow_inflight.fetch_sub(1, std::memory_order_relaxed);
    g_slab_serial_calls.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

namespace heapmem {

constexpr VkDeviceSize kChunk = 32ULL << 20;
constexpr VkDeviceSize kPage = 4096;

VkDeviceSize round_up(VkDeviceSize v, VkDeviceSize a) { return a > 1 ? (v + a - 1) / a * a : v; }

// What a placed resource is (the aliasing log): 'B' buffer (usage = MTLResourceOptions) or 'T' texture
// (usage = MTLTextureUsage).
struct Desc {
    char kind = '?';
    uint64_t fmt = 0, usage = 0;
    uint32_t w = 0, h = 0, mips = 0, layers = 0;
};
std::string desc_str(const Desc& d, VkDeviceSize size) {
    char b[160];
    if (d.kind == 'T') {
        std::snprintf(b, sizeof(b), "texture %s %ux%u mips %u layers %u usage 0x%llx (%.2f MiB)",
                      mtl_pixel_format_name(d.fmt), d.w, d.h, d.mips, d.layers,
                      static_cast<unsigned long long>(d.usage), static_cast<double>(size) / (1024.0 * 1024.0));
    } else if (d.kind == 'B') {
        std::snprintf(b, sizeof(b), "buffer options 0x%llx (%.2f MiB)", static_cast<unsigned long long>(d.usage),
                      static_cast<double>(size) / (1024.0 * 1024.0));
    } else {
        std::snprintf(b, sizeof(b), "resource (%.2f MiB)", static_cast<double>(size) / (1024.0 * 1024.0));
    }
    return b;
}
// The range of a resource made aliasable while it is still alive.
struct AliasRange {
    VkDeviceSize begin = 0, end = 0;
    Desc desc;
};

struct Block {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize base = 0;       // offset of this block in its VkDeviceMemory (0: its own allocation)
    bool slab_backed = false;    // from a 64 MiB heap slab (vk_context): its memory may hold stale data
    VkBuffer zero_buf = VK_NULL_HANDLE;  // over the whole block (TRANSFER_DST): zeroing freed ranges before reuse
    uint32_t type = 0;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool overflow = false;  // beyond the heap's declared size: freed as soon as nothing is bound to it
    uint32_t bound = 0;     // Vulkan objects bound to it, aliasable ones included
    std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> length, coalesced
    // Ranges holding a destroyed image's data (0.1.303, heap): a new image placed over one starts dirty and gets
    // its zero deferred to creation (pending_zero, like the texture pool's PendingTexZero) instead of a fill here.
    // Ranges under a live buffer stay marked (a buffer may or may not zero itself; the mark is conservative).
    // Disjoint from nothing in particular: dirty ranges are free ranges, except the parts a live buffer sits on.
    std::map<VkDeviceSize, VkDeviceSize> dirty;  // offset -> length, coalesced
    std::vector<AliasRange> alias_live;         // aliasable resources still alive
};
struct Heap {
    VkDeviceSize declared = 0, chunk = 0, block_bytes = 0;
    bool dead = false;  // the game released the MTLHeap; resources made from it may live on
    std::vector<std::unique_ptr<Block>> blocks;
    // Diagnostics ("Heap memory per heap"): creation order, MTLStorageMode, resources alive, bytes of ranges they hold;
    // new blocks beyond the declared size because the heap's resources already filled it (Metal would have answered
    // nil) or although they did not (free space too fragmented, or another memory type).
    uint32_t id = 0;
    uint64_t storage = 0;
    uint32_t res = 0;
    VkDeviceSize held = 0, peak_held = 0;
    uint64_t over_full = 0, over_frag = 0;
};
// A placed resource. Owned by g_placed until take(), then by the release path until give_back().
struct Placed {
    std::shared_ptr<Heap> heap;
    Block* block = nullptr;
    VkDeviceSize off = 0, size = 0;
    bool returned = false;  // makeAliasable gave the range back
    bool is_buffer = false;  // MemoryPlaceRequest::is_buffer: a buffer, not an image
    Desc desc;
};
struct Stats {
    uint64_t heaps = 0;                                         // automatic heaps alive
    uint64_t live = 0, held_bytes = 0;                          // placed resources alive / bytes of ranges they hold
    uint64_t placed = 0, placed_bytes = 0;                      // over the run
    uint64_t blocks = 0, block_bytes = 0, free_bytes = 0, overflow_bytes = 0, blocks_freed = 0;
    uint64_t alias_ranges = 0, alias_bytes = 0;                 // ranges makeAliasable gave back (run)
    uint64_t over_alias = 0, over_alias_bytes = 0;              // placements over a live aliasable resource (run)
    uint64_t zeroed = 0, zeroed_bytes = 0;                      // freed ranges zeroed before reuse (run)
    uint64_t dirty_marked = 0, dirty_marked_bytes = 0;         // freed image ranges marked dirty, not filled (run)
    uint64_t dirty_claimed = 0, dirty_claimed_bytes = 0;        // dirty ranges a new image took over (run)
    uint64_t retire_drained = 0, retire_dropped = 0;           // retirement queue: applied / refused (queue full)
    uint64_t fb_heap = 0, fb_dedicated = 0, fb_alloc = 0, fb_map = 0, fb_zero_buf = 0, prefers_dedicated = 0, errors = 0;
};

std::atomic<bool> g_on{false};     // MetalDebugOptions::heap_placement (marker cyport_heap_placement)
std::atomic<bool> g_alias{false};  // MetalDebugOptions::heap_aliasing (the word "alias" in that marker)
std::atomic<bool> g_small_chunks{false};  // MetalDebugOptions::heap_small_blocks (the low-memory default)
std::atomic<uint32_t> g_no_zero_types{0};  // memory types a zeroing buffer cannot be bound to (not placed)
std::atomic<bool> g_any{false};  // something was placed: the release path and makeAliasable look resources up
std::mutex g_mtx;                // guards everything below; taken after g_vk_cmd_mtx, never before it
std::unordered_map<const void*, std::shared_ptr<Heap>> g_heaps;  // automatic MTLHeaps the game holds
std::unordered_map<uint64_t, Placed> g_placed;                    // VkBuffer / VkImage handle -> its range
Stats g_st;
// Retirement queue (0.1.303, heap): ranges makeAliasable gave back and ranges a destroyed resource freed wait
// here until the GPU is done with them, then return to the free list. Completion is the fence-based RetireTicket
// that exists today (make_retire_ticket / retire_ticket_ready: g_completed_seq, advanced when the completion
// thread passes a submit's fence); no timeline-semaphore code is involved. Migration once worker 1's timeline
// semaphores land: take the submit sequence at enqueue (g_last_submitted_seq) instead of a RetireTicket, and
// retire when g_completed_seq reaches it — retire_ticket_ready already reduces to exactly that check once its
// seq_target is set, so only the enqueue and the ready test change. Never set VK_IMAGE_CREATE_ALIAS_BIT on images
// (0.1.177/0.1.178: aliasing through the image flag showed garbage on world textures); the queue is what makes
// reuse safe, not the flag. A freed range enters with the release's ticket (already proven by reap), so it drains
// at once; a makeAliasable range enters with a fresh ticket and waits for the GPU. If the GPU never completes,
// entries stay queued (bounded by kRetireMax; makeAliasable then refuses and keeps the memory, the safe fallback)
// and the heap grows new blocks instead — the game is already wedged in that state, since reap's own tickets
// would never become ready either.
struct RetireEntry {
    Placed placed;            // the range (its Heap shared_ptr keeps the heap — and the block — alive)
    RetireTicket ticket;      // taken at enqueue; ready = the GPU passed the work submitted before it
    bool alias = false;       // true: makeAliasable (resource still alive in g_placed); false: a freed range
    uint64_t handle = 0;      // alias entries: the resource's handle (liveness check at drain time)
};
std::vector<RetireEntry> g_retire;  // under g_mtx; drained by place() / give_back() / make_aliasable(), by the
// ~10 s drain in log_stats() (Task 4: a burst of makeAliasable calls no longer waits for the next resource creation
// to become reusable), and — once wired — by drain_retired() from the GPU completion thread (see below).
constexpr size_t kRetireMax = 8192;  // makeAliasable entries at once; freed entries bypass it (proven tickets)

// Removes g_retire[i] by moving the last element into its place (a plain pop when it is the last: a
// self-move-assign would leave the entry in an unspecified state).
void retire_erase_locked(size_t i) {
    if (i + 1 < g_retire.size()) g_retire[i] = std::move(g_retire.back());
    g_retire.pop_back();
}

// Removes the queued entry for (block, off), if one is waiting — the resource is being destroyed, and its release
// ticket already proved the GPU is done, so the range may come back now instead of at the entry's ticket.
bool take_retire_entry_locked(Block* block, VkDeviceSize off, Placed& out) {
    for (size_t i = 0; i < g_retire.size(); ++i) {
        RetireEntry& e = g_retire[i];
        if (e.placed.block == block && e.placed.off == off) {
            out = std::move(e.placed);
            retire_erase_locked(i);
            return true;
        }
    }
    return false;
}
thread_local const void* t_heap = nullptr;  // the MTLHeap a resource is being made from (heap_new_buf / heap_new_tex)
thread_local bool t_over_alias = false;     // this thread's last placement overlaps a live aliasable resource
thread_local uint64_t t_last_handle = 0;    // ... its handle, and the aliasable resources it overlaps (log)
thread_local std::string t_over_what;
// The range the last place() on this thread took over a dirty range (0.1.303, heap): new_mtl_texture reads it right
// after create_image and registers the texture's deferred zero (pending_tex_zero_add_locked) with it. Set only for
// images; cleared at every place() entry and on cancel(), so a stale value can never leak into another creation.
// Only meaningful while t_heap is set (a heap creation); other textures never read it.
thread_local bool t_needs_zero = false;
thread_local VkBuffer t_zero_whole = VK_NULL_HANDLE;  // the block's zeroing buffer
thread_local VkDeviceSize t_zero_off = 0, t_zero_size = 0;  // the placed range in it

// The pending zero for the texture this thread just placed, if its range was dirty. No locks: thread-local, read
// by new_mtl_texture in the same call as place(). False when the range was clean (fresh device memory or already
// zeroed): the texture needs no creation fill.
bool pending_zero_for(VkBuffer& whole, VkDeviceSize& off, VkDeviceSize& size) {
    if (!t_needs_zero || t_zero_whole == VK_NULL_HANDLE || t_zero_size == 0) return false;
    whole = t_zero_whole;
    off = t_zero_off;
    size = t_zero_size;
    return true;
}

// Sets t_heap for the duration of a heap's newBuffer / newTexture call.
struct Scope {
    const void* prev;
    explicit Scope(const void* heap) : prev(t_heap) { t_heap = heap; }
    ~Scope() { t_heap = prev; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

uint64_t handle_of(VkBuffer b) { return reinterpret_cast<uint64_t>(b); }
uint64_t handle_of(VkImage i) { return reinterpret_cast<uint64_t>(i); }

bool take_range(Block& b, VkDeviceSize size, VkDeviceSize align, VkDeviceSize& off) {
    for (auto it = b.free.begin(); it != b.free.end(); ++it) {
        const VkDeviceSize s = it->first, end = it->first + it->second;
        const VkDeviceSize a = round_up(s, align);
        if (a >= end || end - a < size) continue;
        b.free.erase(it);
        if (a > s) b.free[s] = a - s;
        if (a + size < end) b.free[a + size] = end - (a + size);
        off = a;
        g_st.free_bytes -= size;
        return true;
    }
    return false;
}

void give_range(Block& b, VkDeviceSize off, VkDeviceSize size) {
    VkDeviceSize begin = off, end = off + size;
    auto next = b.free.lower_bound(off);
    const bool overlaps_next = next != b.free.end() && next->first < end;
    const bool overlaps_prev = next != b.free.begin() && std::prev(next)->first + std::prev(next)->second > begin;
    if (overlaps_next || overlaps_prev || end > b.size) {
        if (g_st.errors++ < 8) {
            CYP_LOGE(kTag, "Heap memory: range +0x%llx (%llu B) of a %llu B block is already free; left as it is",
                     static_cast<unsigned long long>(off), static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(b.size));
        }
        return;
    }
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == begin) {
            begin = prev->first;
            b.free.erase(prev);
        }
    }
    if (next != b.free.end() && next->first == end) {
        end = next->first + next->second;
        b.free.erase(next);
    }
    b.free[begin] = end - begin;
    g_st.free_bytes += size;
}

// --- Dirty ranges (0.1.303, heap) ---------------------------------------------------------------
// A freed image range holds the dead texture's data until a new texture proves it overwrites the whole range
// (PendingTexZero) or gets its creation fill. The dirty set tracks those ranges per block, coalesced like the
// free list; a range under a live buffer stays marked (the buffer may or may not have zeroed itself).
bool dirty_overlaps(Block& b, VkDeviceSize off, VkDeviceSize size) {
    const VkDeviceSize end = off + size;
    auto next = b.dirty.lower_bound(off);
    if (next != b.dirty.end() && next->first < end) return true;
    if (next != b.dirty.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second > off) return true;
    }
    return false;
}

// A new image took [off, off+size): the dirty parts under it belong to that image's pending zero now.
void dirty_consume(Block& b, VkDeviceSize off, VkDeviceSize size) {
    const VkDeviceSize end = off + size;
    auto it = b.dirty.lower_bound(off);
    if (it != b.dirty.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second > off) it = prev;
    }
    while (it != b.dirty.end() && it->first < end) {
        const VkDeviceSize ds = it->first, de = it->first + it->second;
        it = b.dirty.erase(it);
        if (ds < off) b.dirty[ds] = off - ds;
        if (de > end) b.dirty[end] = de - end;
    }
}

// A freed image range goes back dirty (give_back, retire drain): the next image placed over it registers its
// pending zero. Coalescing insert; a range already dirty stays dirty.
void dirty_mark(Block& b, VkDeviceSize off, VkDeviceSize size) {
    VkDeviceSize begin = off, end = off + size;
    auto next = b.dirty.lower_bound(off);
    if (next != b.dirty.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second >= begin) {
            begin = prev->first;
            end = std::max(end, prev->first + prev->second);
            b.dirty.erase(prev);
        }
    }
    while (next != b.dirty.end() && next->first <= end) {
        end = std::max(end, next->first + next->second);
        next = b.dirty.erase(next);
    }
    b.dirty[begin] = end - begin;
}

void free_block(Heap& h, Block* b) {
    VkDeviceSize free_sum = 0;
    for (const auto& [o, l] : b->free) free_sum += l;
    if (free_sum != b->size && g_st.errors++ < 8) {
        CYP_LOGE(kTag, "Heap memory: block of %llu B freed with %llu B in its free list (%zu ranges)",
                 static_cast<unsigned long long>(b->size), static_cast<unsigned long long>(free_sum), b->free.size());
    }
    g_st.free_bytes -= std::min<uint64_t>(g_st.free_bytes, free_sum);
    if (b->zero_buf != VK_NULL_HANDLE) vkDestroyBuffer(g_vk->device(), b->zero_buf, nullptr);
    g_vk->free_block(b->mem, b->size, b->mapped != nullptr, b->base);
    if (g_st.blocks) --g_st.blocks;
    g_st.block_bytes -= std::min<uint64_t>(g_st.block_bytes, b->size);
    if (b->overflow) g_st.overflow_bytes -= std::min<uint64_t>(g_st.overflow_bytes, b->size);
    ++g_st.blocks_freed;
    h.block_bytes -= std::min<VkDeviceSize>(h.block_bytes, b->size);
    for (size_t i = 0; i < h.blocks.size(); ++i) {
        if (h.blocks[i].get() == b) {
            h.blocks.erase(h.blocks.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
}

// Frees `b` when nothing is bound to it and it no longer counts as the heap's reserved memory.
void drop_block_if_idle(Heap& h, Block* b) {
    if (b->bound == 0 && (h.dead || b->overflow)) free_block(h, b);
}

void unplace_locked(Placed& p) {
    if (!p.block) return;
    Block& b = *p.block;
    if (p.heap->res) --p.heap->res;
    if (!p.returned) {
        // An image range goes back dirty (a cancelled placement consumed dirty marks; a stale handle's range
        // held the dead resource's data): its next owner registers the pending zero. Buffers never consumed
        // dirty marks, so theirs stay as they were.
        if (!p.is_buffer) dirty_mark(b, p.off, p.size);
        give_range(b, p.off, p.size);
        g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
        p.heap->held -= std::min<VkDeviceSize>(p.heap->held, p.size);
    } else {
        // Made aliasable and still alive: the range is either already back (drained: in alias_live, its held
        // bytes went at the drain, and it was dirty-marked there) or still queued. A queued range comes back
        // now — the release ticket proved the GPU is done — and its held bytes go now; a drained one just
        // leaves alias_live.
        Placed queued;
        if (take_retire_entry_locked(p.block, p.off, queued)) {
            if (!p.is_buffer) dirty_mark(b, p.off, p.size);
            give_range(b, p.off, p.size);
            g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
            p.heap->held -= std::min<VkDeviceSize>(p.heap->held, p.size);
        } else {
            auto& al = b.alias_live;
            for (size_t i = 0; i < al.size(); ++i) {
                if (al[i].begin == p.off && al[i].end == p.off + p.size) {
                    al[i] = al.back();
                    al.pop_back();
                    break;
                }
            }
        }
    }
    if (g_st.live) --g_st.live;
    if (b.bound) --b.bound;
    drop_block_if_idle(*p.heap, p.block);
    p.block = nullptr;
    p.heap.reset();
}

// Applies one retirement-queue entry whose ticket is ready (caller holds g_mtx): the range returns to the free
// list. A freed image range goes back dirty (its next owner registers the pending zero). A makeAliasable range
// goes back dirty too when the resource is an image, joins alias_live (placements over it are logged as before),
// and its held bytes go now (the resource still lives, but the memory is reusable). A freed range whose
// makeAliasable entry already drained is already back (in alias_live): it just leaves alias_live, and its held
// bytes are not subtracted twice.
void retire_apply_locked(RetireEntry& e) {
    Block& b = *e.placed.block;
    Placed& p = e.placed;
    if (!p.is_buffer) dirty_mark(b, p.off, p.size);
    if (!e.alias) {
        // A queued makeAliasable entry for this range is moot now: the resource is gone, this entry returns it.
        Placed moot;
        take_retire_entry_locked(p.block, p.off, moot);
        bool in_alias_live = false;
        auto& al = b.alias_live;
        for (size_t i = 0; i < al.size(); ++i) {
            if (al[i].begin == p.off && al[i].end == p.off + p.size) {
                al[i] = al.back();
                al.pop_back();
                in_alias_live = true;
                break;
            }
        }
        if (p.heap->res) --p.heap->res;
        if (!in_alias_live) {
            give_range(b, p.off, p.size);
            g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
            p.heap->held -= std::min<VkDeviceSize>(p.heap->held, p.size);
        }
        if (g_st.live) --g_st.live;
        if (b.bound) --b.bound;
        drop_block_if_idle(*p.heap, p.block);
    } else {
        give_range(b, p.off, p.size);
        b.alias_live.push_back(AliasRange{p.off, p.off + p.size, p.desc});
        g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
        p.heap->held -= std::min<VkDeviceSize>(p.heap->held, p.size);
        drop_block_if_idle(*p.heap, p.block);
    }
    ++g_st.retire_drained;
}

// Sweeps the retirement queue (caller holds g_mtx): entries whose ticket the GPU passed are applied. Called by
// place() (before taking a range), give_back() and make_aliasable(), so a queued range becomes reusable on the
// next resource creation or release after its ticket is ready — and a freed range, whose ticket reap already
// proved, is applied in the same call that enqueued it. log_stats() drains too (Task 4), so a ready range waits
// at most one ~10 s window even when the game stops creating resources. An alias entry is dropped, not applied,
// when its resource no longer holds that exact range (destroyed meanwhile: the freed entry already returned it;
// the handle reused for a different range: unplace_locked already returned it).
void drain_retired_locked() {
    for (size_t i = 0; i < g_retire.size();) {
        RetireEntry& e = g_retire[i];
        if (e.alias) {
            auto it = e.handle != 0 ? g_placed.find(e.handle) : g_placed.end();
            if (it == g_placed.end() || it->second.block != e.placed.block || it->second.off != e.placed.off) {
                retire_erase_locked(i);
                continue;
            }
        }
        if (!retire_ticket_ready(e.ticket)) {
            ++i;
            continue;
        }
        RetireEntry done = std::move(e);
        retire_erase_locked(i);
        retire_apply_locked(done);
    }
}

// Drain entry for the GPU completion thread (cyp-mtl-done, Task 4): takes g_mtx and returns ranges whose ticket
// the GPU passed, so a burst of makeAliasable calls does not wait for the next resource creation (or the ~10 s
// drain in log_stats) to become reusable. NOT wired yet: the completion thread lives in
// metal_runtime_submit_completion.inl, which Task 4 does not own — wire one call right after g_completed_seq
// advances there. Safe to call from any thread; cheap when the queue is empty (and a no-op before anything was
// ever placed). No timeline-semaphore value is involved: the RetireTicket's seq_target already is the submitted
// sequence the GPU must pass, which is what the spec's last_used_timeline / completed_timeline pair would carry —
// a queue timeline semaphore to wait on does not exist yet (submit_commit.inl: the vkWaitForFences loop
// replacement is still future work), so there is nothing to migrate the ticket to.
void drain_retired() {
    if (!g_any.load(std::memory_order_relaxed) || !g_vk) return;
    std::lock_guard lk(g_mtx);
    drain_retired_locked();
}

// Enqueues a freed range with its release's ticket (caller holds g_mtx). The ticket is already proven by reap,
// so the caller drains right after and the range is applied at once; if the ticket somehow is not ready yet, the
// range simply waits in the queue instead of being reused early.
void retire_enqueue_locked(Placed p, RetireTicket ticket) {
    RetireEntry e;
    e.placed = std::move(p);
    e.ticket = ticket;
    e.alias = false;
    g_retire.push_back(std::move(e));
}

// A VkBuffer over the whole block (TRANSFER_DST), for zeroing ranges in the init batch: the deferred creation
// fill of a texture placed over a dirty range (pending_zero), recorded by record_pending_zero_fills_locked. Like
// texmem::make_block: without it the block cannot safely reuse ranges.
bool make_zero_buffer(Block& b) {
    VkDevice dev = g_vk->device();
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = b.size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkMemoryRequirements req{};
    bool ok = vkCreateBuffer(dev, &bci, nullptr, &b.zero_buf) == VK_SUCCESS;
    if (ok) {
        vkGetBufferMemoryRequirements(dev, b.zero_buf, &req);
        ok = (req.memoryTypeBits & (1u << std::min<uint32_t>(b.type, 31))) && req.size <= b.size &&
             vkBindBufferMemory(dev, b.zero_buf, b.mem, b.base) == VK_SUCCESS;  // slab-backed: the block starts at base
    }
    if (!ok) {
        if (b.zero_buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, b.zero_buf, nullptr);
        b.zero_buf = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

// MemoryPlacer::place (ctx = the MTLHeap).
bool place(void* ctx, const vk::MemoryPlaceRequest& r, vk::MemoryPlacement& out) {
    std::lock_guard lk(g_mtx);
    t_over_alias = false;
    t_needs_zero = false;  // a stale pending zero must never leak into this creation
    t_zero_whole = VK_NULL_HANDLE;
    t_zero_off = t_zero_size = 0;
    auto hit = g_heaps.find(ctx);
    if (hit == g_heaps.end()) {
        ++g_st.fb_heap;  // not an automatic heap, or placement is off
        return false;
    }
    if (r.requires_dedicated) {
        ++g_st.fb_dedicated;
        return false;
    }
    if ((g_no_zero_types.load(std::memory_order_relaxed) >> std::min<uint32_t>(r.mem_type, 31)) & 1u) {
        ++g_st.fb_zero_buf;  // no zeroing buffer on this memory type: its ranges cannot be reused safely
        return false;
    }
    if (r.prefers_dedicated) ++g_st.prefers_dedicated;
    const std::shared_ptr<Heap> hp = hit->second;
    Heap& h = *hp;
    drain_retired_locked();  // ranges whose ticket the GPU passed become reusable by this placement
    const VkDeviceSize gran = g_vk->buffer_image_granularity();
    const VkDeviceSize align = std::max<VkDeviceSize>(std::max<VkDeviceSize>(1, r.req.alignment), gran);
    const VkDeviceSize size = round_up(std::max<VkDeviceSize>(1, r.req.size), gran);
    Block* blk = nullptr;
    VkDeviceSize off = 0;
    for (auto& b : h.blocks) {
        // A slab-backed block's base is kHeapSlabAlign aligned: it only serves alignments up to that (a larger
        // alignment takes a block of its own, whose base is 0). Direct blocks serve any alignment.
        if (b->type == r.mem_type && (!b->slab_backed || align <= vk::VkContext::kHeapSlabAlign) &&
            take_range(*b, size, align, off)) {
            blk = b.get();
            break;
        }
    }
    if (!blk) {
        // The rest of the declared size in chunks; a resource larger than that gets a block of its own size.
        // The block usually comes from a heap slab (no vkAllocateMemory on this thread); a block the slabs
        // cannot serve falls back to its own allocation, as before.
        const VkDeviceSize remain = h.declared > h.block_bytes ? h.declared - h.block_bytes : 0;
        const VkDeviceSize bsize = std::max(std::min(h.chunk, remain), round_up(size, kPage));
        auto nb = std::make_unique<Block>();
        if (!allocate_block_serialized(bsize, r.mem_type, nb->mem, nb->base, nb->slab_backed, align)) {
            ++g_st.fb_alloc;
            return false;
        }
        nb->type = r.mem_type;
        nb->size = bsize;
        nb->overflow = h.block_bytes + bsize > h.declared;
        if (!make_zero_buffer(*nb)) {  // no zeroing buffer: the block cannot safely reuse ranges
            g_vk->free_block(nb->mem, bsize, false, nb->base);
            g_no_zero_types.fetch_or(1u << std::min<uint32_t>(r.mem_type, 31), std::memory_order_relaxed);
            ++g_st.fb_zero_buf;
            CYP_LOGW(kTag, "Heap memory: no zeroing buffer on memory type %u for a %llu B block: heap resources of "
                     "that type keep their own allocation", r.mem_type,
                     static_cast<unsigned long long>(bsize));
            return false;
        }
        if (nb->overflow) ++(h.held + size > h.declared ? h.over_full : h.over_frag);
        nb->free[0] = bsize;
        if (nb->slab_backed) {
            // Slab memory may hold a destroyed resource's data (fresh device memory is zero; a reused slab is
            // not): the whole block starts dirty, and the first image placed in it registers its pending zero.
            dirty_mark(*nb, 0, bsize);
        }
        h.block_bytes += bsize;
        ++g_st.blocks;
        g_st.block_bytes += bsize;
        g_st.free_bytes += bsize;
        if (nb->overflow) g_st.overflow_bytes += bsize;
        blk = nb.get();
        h.blocks.push_back(std::move(nb));
        take_range(*blk, size, align, off);  // offset 0 of an empty block: always fits
    }
    if (r.need_map && !blk->mapped) {
        blk->mapped = g_vk->map_block(blk->mem, blk->size, blk->base);
        if (!blk->mapped) {
            give_range(*blk, off, size);
            ++g_st.fb_map;
            drop_block_if_idle(h, blk);
            return false;
        }
    }
    // A new image over a dirty range starts dirty: its zero is deferred to creation (the stash below), where
    // new_mtl_texture registers it with PendingTexZero — filled only if replaceRegion copies do not cover the
    // whole texture first. A buffer leaves the dirty marks in place: it may or may not zero itself at creation
    // (new_mtl_buffer), so the marks stay as the conservative state for the next image.
    if (!r.is_buffer && blk->zero_buf != VK_NULL_HANDLE && dirty_overlaps(*blk, off, size)) {
        dirty_consume(*blk, off, size);
        t_needs_zero = true;
        t_zero_whole = blk->zero_buf;
        t_zero_off = off;
        t_zero_size = size;
        ++g_st.dirty_claimed;
        g_st.dirty_claimed_bytes += size;
    }
    ++blk->bound;
    bool over_alias = false;
    t_over_what.clear();
    for (const AliasRange& a : blk->alias_live) {
        if (off < a.end && a.begin < off + size) {
            if (over_alias) t_over_what += "; ";
            over_alias = true;
            if (t_over_what.size() < 600) {
                t_over_what += desc_str(a.desc, a.end - a.begin);
                char o[48];
                std::snprintf(o, sizeof(o), " at +0x%llx", static_cast<unsigned long long>(a.begin));
                t_over_what += o;
            }
        }
    }
    if (over_alias) {
        ++g_st.over_alias;
        g_st.over_alias_bytes += size;
    }
    t_over_alias = over_alias;
    t_last_handle = r.handle;
    auto [it, inserted] = g_placed.try_emplace(r.handle);
    if (!inserted) {
        // A handle still in the table belongs to an object destroyed without take(): give its range back first.
        if (g_st.errors++ < 8) {
            CYP_LOGE(kTag, "Heap memory: handle 0x%llx placed again while still listed (destroyed without release)",
                     static_cast<unsigned long long>(r.handle));
        }
        unplace_locked(it->second);
    }
    it->second = Placed{hp, blk, off, size, false, r.is_buffer};
    ++h.res;
    h.held += size;
    h.peak_held = std::max(h.peak_held, h.held);
    ++g_st.live;
    g_st.held_bytes += size;
    ++g_st.placed;
    g_st.placed_bytes += size;
    g_any.store(true, std::memory_order_relaxed);
    out.memory = blk->mem;
    out.offset = blk->base + off;  // slab-backed: the block starts at base in its VkDeviceMemory
    out.mapped = blk->mapped ? static_cast<uint8_t*>(blk->mapped) + off : nullptr;
    return true;
}

// MemoryPlacer::cancel: the object could not be completed after place().
void cancel(void*, uint64_t handle) {
    std::lock_guard lk(g_mtx);
    t_needs_zero = false;  // this placement's pending zero never reaches a texture
    t_zero_whole = VK_NULL_HANDLE;
    t_zero_off = t_zero_size = 0;
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return;
    Placed p = std::move(it->second);
    g_placed.erase(it);
    unplace_locked(p);  // an image range goes back dirty (unplace_locked); the GPU never saw it
}

// Before a released buffer / image is destroyed: its placement leaves the table (the handle value may be reused by
// another thread as soon as the object is gone). Empty (block == nullptr) when it was not placed.
Placed take(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return {};
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return {};
    Placed p = std::move(it->second);
    g_placed.erase(it);
    return p;
}

// After it was destroyed (its GPU work is done: the RetireTicket passed): the range goes onto the retirement
// queue with that ticket and is applied by the drain in the same call — an image range goes back dirty instead of
// being filled here, so the next texture placed over it is zeroed at creation only if replaceRegion copies do
// not cover it first (pending_zero; the 0.1.177/0.1.178 garbage was reused memory that was not zeroed, and a
// dirty mark is what still prevents it). The fill used to be recorded in the init batch here: 4,598 ranges,
// 2,407 MiB in the last window of log 221842, most of them for textures the game then fully overwrote. The
// recording lock is gone with the fill (g_init_mtx is no longer taken here), so no placement can take the range
// before the drain marks it — the mark and the return to the free list happen in the same g_mtx section, and the
// pending zero is registered at the next texture's creation, before its init-batch transition. Buffers are NOT
// marked dirty here either (as before): a new buffer is zeroed at creation in new_mtl_buffer, and the game may
// CPU-write a mapped buffer between this range being freed and the next use — zeroing it here would clobber the
// game's data. `proven` is the release's RetireTicket (reap only calls this for ready releases).
void give_back(Placed& p, RetireTicket proven) {
    if (!p.block) return;
    std::lock_guard lk(g_mtx);
    if (!p.is_buffer) {
        ++g_st.dirty_marked;
        g_st.dirty_marked_bytes += p.size;
    }
    retire_enqueue_locked(std::move(p), proven);
    drain_retired_locked();
    p.block = nullptr;
    p.heap.reset();
}

// After a heap resource was created: what it is (the aliasing log). Logs a placement over live aliasable resources.
void note_desc(uint64_t handle, const Desc& d) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return;
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return;
    it->second.desc = d;
    if (handle != t_last_handle || !t_over_alias) return;
    static uint32_t s_logged = 0;
    if (s_logged >= 400) return;
    ++s_logged;
    const Placed& p = it->second;
    CYP_LOGI(kTag, "Heap alias use #%u: heap %u (%.2f MiB) +0x%llx: new %s over %s", s_logged, p.heap->id,
             static_cast<double>(p.heap->declared) / (1024.0 * 1024.0), static_cast<unsigned long long>(p.off),
             desc_str(d, p.size).c_str(), t_over_what.c_str());
}

// -[MTLResource makeAliasable]: false = the resource was not placed or aliasing is off (nothing to give back).
bool make_aliasable(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return false;
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return false;
    Placed& p = it->second;
    if (p.returned) return true;
    {
        static uint32_t s_logged = 0;
        if (s_logged < 400) {
            ++s_logged;
            CYP_LOGI(kTag, "Heap makeAliasable #%u: heap %u (%.2f MiB, %u resources, %.2f MiB held) +0x%llx: %s%s",
                     s_logged, p.heap->id, static_cast<double>(p.heap->declared) / (1024.0 * 1024.0), p.heap->res,
                     static_cast<double>(p.heap->held) / (1024.0 * 1024.0), static_cast<unsigned long long>(p.off),
                     desc_str(p.desc, p.size).c_str(),
                     g_alias.load(std::memory_order_relaxed) ? "" : " (aliasing off: memory kept)");
        }
    }
    if (!g_alias.load(std::memory_order_relaxed)) return false;
    if (g_retire.size() >= kRetireMax) {
        // The GPU has not completed anything for a long time (or the queue is full of makeAliasable ranges):
        // keep the memory, the safe fallback, instead of handing the range out while the GPU may still use it.
        // (Freed ranges bypass the cap: their tickets are already proven, so they never pile up here.)
        ++g_st.retire_dropped;
        static uint32_t s_full_logged = 0;
        if (s_full_logged++ < 8) {
            CYP_LOGW(kTag, "Heap makeAliasable: retirement queue full (%zu ranges); the range is kept, not given back",
                     g_retire.size());
        }
        return false;
    }
    p.returned = true;
    // The range does NOT go back yet: GPU work submitted before this call may still read it (the game orders its
    // own aliased work, but the runtime must not place a new resource over memory the GPU has not finished with).
    // It is enqueued with a fresh ticket and returns to the free list when the drain sees the GPU pass it — the
    // held bytes and alias_live move at the drain, not here. No VK_IMAGE_CREATE_ALIAS_BIT is set on the image:
    // the queue is what makes reuse safe, not the flag (0.1.177/0.1.178).
    RetireEntry e;
    e.placed = p;  // a copy: the resource stays live in g_placed (returned=true)
    e.ticket = make_retire_ticket();
    e.alias = true;
    e.handle = handle;
    g_retire.push_back(std::move(e));
    ++g_st.alias_ranges;
    g_st.alias_bytes += p.size;
    drain_retired_locked();  // older entries may be ready (this one is not: its ticket is fresh)
    return true;
}

bool is_aliasable(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return false;
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    return it != g_placed.end() && it->second.returned;
}

void heap_gone_locked(std::unordered_map<const void*, std::shared_ptr<Heap>>::iterator it) {
    std::shared_ptr<Heap> h = std::move(it->second);
    g_heaps.erase(it);
    if (g_st.heaps) --g_st.heaps;
    h->dead = true;
    // Blocks nothing is bound to go now; the others when their last resource does (each Placed keeps the Heap).
    std::vector<Block*> idle;
    for (auto& b : h->blocks) {
        if (b->bound == 0) idle.push_back(b.get());
    }
    for (Block* b : idle) free_block(*h, b);
}

// -[MTLDevice newHeapWithDescriptor:] (type: MTLHeapType, 0 = automatic; storage: MTLStorageMode).
void heap_created(const void* heap, uint64_t type, uint64_t size, uint64_t storage) {
    static uint32_t s_next_id = 0;
    std::lock_guard lk(g_mtx);
    if (auto it = g_heaps.find(heap); it != g_heaps.end()) heap_gone_locked(it);  // address of a released heap
    ++s_next_id;
    if (!g_on.load(std::memory_order_relaxed) || type != 0 || size == 0) return;
    auto h = std::make_shared<Heap>();
    h->declared = size;
    // 16 MiB blocks when placement is the low-memory default (docs/memory-8gb.md): 42 heaps each leave up to a block of
    // tail free (110-147 MiB "free inside" in log 174552); a larger resource still gets a block of its own size.
    const VkDeviceSize chunk = g_small_chunks.load(std::memory_order_relaxed) ? (16ULL << 20) : kChunk;
    h->chunk = std::max<VkDeviceSize>(kPage, std::min<VkDeviceSize>(chunk, round_up(size, kPage)));
    h->id = s_next_id;
    h->storage = storage;
    g_heaps.emplace(heap, std::move(h));
    ++g_st.heaps;
}

// The heap object's destructor (the game released it).
void heap_gone(const void* heap) {
    std::lock_guard lk(g_mtx);
    if (auto it = g_heaps.find(heap); it != g_heaps.end()) heap_gone_locked(it);
}

// "Heap memory per heap", every 6th window (~1 min): the live automatic heaps grouped by declared size, so it shows
// where block memory goes beyond what the resources hold (fragmentation, memory types) and which heaps the game
// fills past their declared size (a Metal heap would answer nil there; this one never refuses).
void log_per_heap() {
    static uint32_t s_calls = 0;
    if (s_calls++ % 6 != 0) return;
    struct Cls {
        uint32_t heaps = 0, res = 0, blocks = 0, over_blocks = 0;
        uint64_t storages = 0;  // bit per MTLStorageMode
        uint32_t types = 0;     // bit per memory type of the blocks
        VkDeviceSize held = 0, peak = 0, block_bytes = 0, over_bytes = 0, free = 0, max_free = 0;
        uint64_t over_full = 0, over_frag = 0;
    };
    std::map<VkDeviceSize, Cls> by_size;  // declared size -> class
    {
        std::lock_guard lk(g_mtx);
        for (const auto& [ptr, hp] : g_heaps) {
            const Heap& h = *hp;
            Cls& c = by_size[h.declared];
            ++c.heaps;
            c.res += h.res;
            c.storages |= 1ULL << std::min<uint64_t>(h.storage, 63);
            c.held += h.held;
            c.peak += h.peak_held;
            c.over_full += h.over_full;
            c.over_frag += h.over_frag;
            for (const auto& b : h.blocks) {
                ++c.blocks;
                c.types |= 1u << std::min<uint32_t>(b->type, 31);
                c.block_bytes += b->size;
                if (b->overflow) {
                    ++c.over_blocks;
                    c.over_bytes += b->size;
                }
                for (const auto& [o, l] : b->free) {
                    c.free += l;
                    c.max_free = std::max(c.max_free, l);
                }
            }
        }
    }
    if (by_size.empty()) return;
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::string line;
    size_t part = 0;
    auto flush = [&](bool last) {
        if (line.empty() || (!last && line.size() < 1500)) return;
        CYP_LOGI(kTag, "Heap memory per heap (%zu)%s", ++part, line.c_str());
        line.clear();
    };
    for (auto it = by_size.rbegin(); it != by_size.rend(); ++it) {
        const Cls& c = it->second;
        char b[400];
        std::snprintf(b, sizeof(b),
                      " | %.2f MiB x%u st 0x%llx: res %u, held %.1f (peak sum %.1f), blocks %u %.1f MiB types 0x%x (beyond "
                      "declared %u %.1f MiB: %llu full / %llu fragmented), free %.1f (largest %.2f)",
                      mib(it->first), c.heaps, static_cast<unsigned long long>(c.storages), c.res, mib(c.held),
                      mib(c.peak), c.blocks, mib(c.block_bytes), c.types, c.over_blocks, mib(c.over_bytes),
                      static_cast<unsigned long long>(c.over_full), static_cast<unsigned long long>(c.over_frag),
                      mib(c.free), mib(c.max_free));
        line += b;
        flush(false);
    }
    flush(true);
}

// "Heap memory" line, every ~10 s next to "Heaps (M4)".
void log_stats(double secs) {
    Stats s;
    size_t retire_pending = 0;
    {
        std::lock_guard lk(g_mtx);
        // (Task 4) the other drains are place() / give_back() / make_aliasable(): if the game stopped creating
        // resources, ranges whose ticket the GPU passed would sit queued — and the heap keep growing new blocks —
        // until the next creation. Drain here too, so a ready range waits at most one ~10 s window.
        if (g_any.load(std::memory_order_relaxed)) drain_retired_locked();
        s = g_st;
        retire_pending = g_retire.size();
    }
    if (s.placed == 0 && s.fb_heap == 0 && s.blocks == 0) return;
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    const std::string errors = s.errors ? " | ERRORS " + std::to_string(s.errors) + " (see the first ones above)" : "";
    const vk::VkContext::HeapSlabStats slabs = g_vk ? g_vk->heap_slab_stats() : vk::VkContext::HeapSlabStats{};
    CYP_LOGI(kTag,
             "Heap memory %.1fs: placement %s, %llu automatic heaps | %llu blocks %.1f MiB (%.1f MiB beyond the heaps' "
             "declared sizes), free inside them %.1f MiB | placed resources alive %llu holding %.1f MiB | run: %llu "
             "placed (%.1f MiB), makeAliasable gave back %llu ranges (%.1f MiB), %llu placed over a still-alive "
             "aliasable resource (%.1f MiB), %llu blocks freed, %llu ranges zeroed before reuse (%.1f MiB), dirty "
             "ranges marked %llu (%.1f MiB), claimed by a new texture %llu (%.1f MiB) | retire queue %zu ranges "
             "waiting, %llu drained, %llu refused (queue full) | slabs %llu (%.1f MiB, free %.1f MiB), carved %llu "
             "(%.1f MiB), direct %llu (%.1f MiB), drained %llu, slab alloc serialized %llu (%llu waited, %.1f ms "
             "held, %.1f ms waited) | own allocation instead: %llu not from an automatic "
             "heap or placement off, %llu dedicated required, %llu block allocation failed, %llu map failed, %llu no "
             "zeroing buffer (driver prefers dedicated %llu x)%s",
             secs,
             !g_on.load(std::memory_order_relaxed) ? "off"
             : g_alias.load(std::memory_order_relaxed) ? "on, aliasing on" : "on, aliasing off",
             static_cast<unsigned long long>(s.heaps),
             static_cast<unsigned long long>(s.blocks), mib(s.block_bytes), mib(s.overflow_bytes), mib(s.free_bytes),
             static_cast<unsigned long long>(s.live), mib(s.held_bytes), static_cast<unsigned long long>(s.placed),
             mib(s.placed_bytes), static_cast<unsigned long long>(s.alias_ranges), mib(s.alias_bytes),
             static_cast<unsigned long long>(s.over_alias), mib(s.over_alias_bytes),
             static_cast<unsigned long long>(s.blocks_freed), static_cast<unsigned long long>(s.zeroed),
             mib(s.zeroed_bytes), static_cast<unsigned long long>(s.dirty_marked), mib(s.dirty_marked_bytes),
             static_cast<unsigned long long>(s.dirty_claimed), mib(s.dirty_claimed_bytes), retire_pending,
             static_cast<unsigned long long>(s.retire_drained), static_cast<unsigned long long>(s.retire_dropped),
             static_cast<unsigned long long>(slabs.slabs), mib(slabs.slab_bytes), mib(slabs.free_bytes),
             static_cast<unsigned long long>(slabs.carved), mib(slabs.carved_bytes),
             static_cast<unsigned long long>(slabs.direct), mib(slabs.direct_bytes),
             static_cast<unsigned long long>(slabs.drained),
             static_cast<unsigned long long>(g_slab_serial_calls.load(std::memory_order_relaxed)),
             static_cast<unsigned long long>(g_slab_serial_waited.load(std::memory_order_relaxed)),
             static_cast<double>(g_slab_serial_hold_ns.load(std::memory_order_relaxed)) * 1e-6,
             static_cast<double>(g_slab_serial_wait_ns.load(std::memory_order_relaxed)) * 1e-6,
             static_cast<unsigned long long>(s.fb_heap),
             static_cast<unsigned long long>(s.fb_dedicated), static_cast<unsigned long long>(s.fb_alloc),
             static_cast<unsigned long long>(s.fb_map), static_cast<unsigned long long>(s.fb_zero_buf),
             static_cast<unsigned long long>(s.prefers_dedicated),
             errors.c_str());
    log_per_heap();
}

}  // namespace heapmem

// --- Texture memory pool (docs/optimization-audit-5.md P10) ---------------------------------------
// Log 224602 (M9 lines): while the world streams in, the game creates bursts of 1-2 MiB textures on 4-5 worker
// threads at once, and each one's own vkAllocateMemory took 4-27 ms instead of < 0.5 ms (frames of 150 ms with
// 120-181 ms of allocation inside). Now such textures share memory blocks:
// - which: not from an MTLHeap (heapmem has those), no RenderTarget / ShaderWrite / ShaderAtomic usage (render
//   targets and storage images keep their own allocation: rare, large, and where compression state matters), memory
//   requirement up to kMaxSize, the driver does not require a dedicated allocation;
// - blocks of kBlock per memory type, first fit at the image's alignment (only optimal-tiling images live in them, so
//   bufferImageGranularity does not apply);
// - each block has a VkBuffer over all of it, used only to zero ranges. New device memory is zero, and textures the
//   game reads before writing all of them (mip levels not streamed in yet) showed black, not stale data. A range
//   given back by a destroyed texture (after its RetireTicket: GPU done) is filled with zeros in the init batch at
//   once, which runs before any later work that could use a new texture placed there (its transition out of
//   UNDEFINED is recorded behind that batch's barrier), so a placed texture also starts on zeros (P6's garbage came
//   from reused memory that was not zeroed);
// - an empty block is freed after it stayed empty for kIdlePresents presents (its zeroing work is done by then), one
//   spare empty block per memory type is kept for the next burst.
// "Texture memory (P10)" line every ~10 s; the marker cyport_no_texture_pool turns the pool off.
namespace texmem {

constexpr VkDeviceSize kBlock = 32ULL << 20;
constexpr VkDeviceSize kMaxSize = 4ULL << 20;
constexpr uint64_t kIdlePresents = 300;

VkDeviceSize round_up(VkDeviceSize v, VkDeviceSize a) { return a > 1 ? (v + a - 1) / a * a : v; }

struct Block {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize base = 0;       // offset of this block in its VkDeviceMemory (0: its own allocation)
    bool slab_backed = false;    // from a 64 MiB heap slab (vk_context): its memory may hold stale data
    VkBuffer zero_buf = VK_NULL_HANDLE;  // whole block, TRANSFER_DST: vkCmdFillBuffer of freed ranges
    uint32_t type = 0;
    uint32_t bound = 0;           // textures placed in it
    uint64_t empty_since = 0;     // g_present_count when `bound` last fell to 0
    std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> length, coalesced
};
struct Placed {
    Block* block = nullptr;
    VkDeviceSize off = 0, size = 0;
};
struct Stats {
    uint64_t blocks = 0, block_bytes = 0, held_bytes = 0, live = 0;
    uint64_t placed = 0, placed_bytes = 0, zeroed = 0, zeroed_bytes = 0, blocks_made = 0, blocks_freed = 0;
    uint64_t fb_size = 0, fb_dedicated = 0, fb_alloc = 0, fb_zero_buf = 0, prefers_dedicated = 0, errors = 0;
};

std::atomic<bool> g_on{true};    // MetalDebugOptions::texture_pool (off: marker cyport_no_texture_pool)
std::atomic<bool> g_any{false};  // something was placed: the release path looks textures up
std::atomic<uint32_t> g_no_zero_types{0};  // memory types a zeroing buffer cannot be bound to (not pooled)
// Guards everything below. Taken after g_vk_cmd_mtx (never before it) and before g_init_mtx (give_back holds it while
// recording the zero fill into the init batch, so no placement can take the range before the fill is queued).
std::mutex g_mtx;
std::vector<std::unique_ptr<Block>> g_blocks;
std::unordered_map<uint64_t, Placed> g_placed;  // VkImage handle -> its range
Stats g_st;

bool take_range(Block& b, VkDeviceSize size, VkDeviceSize align, VkDeviceSize& off) {
    for (auto it = b.free.begin(); it != b.free.end(); ++it) {
        const VkDeviceSize s = it->first, end = it->first + it->second;
        const VkDeviceSize a = round_up(s, align);
        if (a >= end || end - a < size) continue;
        b.free.erase(it);
        if (a > s) b.free[s] = a - s;
        if (a + size < end) b.free[a + size] = end - (a + size);
        off = a;
        return true;
    }
    return false;
}

void give_range(Block& b, VkDeviceSize off, VkDeviceSize size) {
    VkDeviceSize begin = off, end = off + size;
    auto next = b.free.lower_bound(off);
    const bool overlaps_next = next != b.free.end() && next->first < end;
    const bool overlaps_prev = next != b.free.begin() && std::prev(next)->first + std::prev(next)->second > begin;
    if (overlaps_next || overlaps_prev || end > kBlock) {
        if (g_st.errors++ < 8) {
            CYP_LOGE(kTag, "Texture memory: range +0x%llx (%llu B) is already free; left as it is",
                     static_cast<unsigned long long>(off), static_cast<unsigned long long>(size));
        }
        return;
    }
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == begin) {
            begin = prev->first;
            b.free.erase(prev);
        }
    }
    if (next != b.free.end() && next->first == end) {
        end = next->first + next->second;
        b.free.erase(next);
    }
    b.free[begin] = end - begin;
}

// Caller holds g_mtx.
bool place_locked(const vk::MemoryPlaceRequest& r, VkDeviceSize size, VkDeviceSize align, vk::MemoryPlacement& out) {
    for (auto& b : g_blocks) {
        VkDeviceSize off = 0;
        if (b->type != r.mem_type || !take_range(*b, size, align, off)) continue;
        ++b->bound;
        g_placed[r.handle] = Placed{b.get(), off, size};
        ++g_st.live;
        g_st.held_bytes += size;
        ++g_st.placed;
        g_st.placed_bytes += size;
        g_any.store(true, std::memory_order_relaxed);
        out.memory = b->mem;
        out.offset = b->base + off;  // slab-backed: the block starts at base in its VkDeviceMemory
        out.mapped = nullptr;
        return true;
    }
    return false;
}

// A new block of memory type `type` with its zeroing buffer (outside g_mtx: the allocation can take tens of ms).
// Its allocate_block is serialised with heapmem::place's (allocate_block_serialized, Task 4): without it several
// threads making blocks at once each grew their own 64 MiB slab.
// A slab-backed block starts life holding a destroyed resource's data, not zeros (fresh device memory is zero;
// a reused slab is not), so the whole block is filled in the init batch before any texture is placed in it —
// the fill is recorded here, ahead of the textures' create ops, and runs before any of them can be read.
std::unique_ptr<Block> make_block(uint32_t type) {
    auto b = std::make_unique<Block>();
    b->type = type;
    if (!allocate_block_serialized(kBlock, type, b->mem, b->base, b->slab_backed, vk::VkContext::kHeapSlabAlign)) return nullptr;
    VkDevice dev = g_vk->device();
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = kBlock;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkMemoryRequirements req{};
    bool ok = vkCreateBuffer(dev, &bci, nullptr, &b->zero_buf) == VK_SUCCESS;
    if (ok) {
        vkGetBufferMemoryRequirements(dev, b->zero_buf, &req);
        ok = (req.memoryTypeBits & (1u << type)) && req.size <= kBlock &&
             vkBindBufferMemory(dev, b->zero_buf, b->mem, b->base) == VK_SUCCESS;
    }
    if (!ok) {
        CYP_LOGW(kTag, "Texture memory: no zeroing buffer on memory type %u (bits 0x%x, size %llu): textures of that "
                 "type keep their own allocation", type, req.memoryTypeBits, static_cast<unsigned long long>(req.size));
        g_no_zero_types.fetch_or(1u << std::min<uint32_t>(type, 31), std::memory_order_relaxed);
        if (b->zero_buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, b->zero_buf, nullptr);
        g_vk->free_block(b->mem, kBlock, false, b->base);
        return nullptr;
    }
    if (b->slab_backed) {
        // No init batch (Vulkan refused one, logged by init_begin_locked): the block cannot safely be used —
        // its ranges would start on stale data. Give the slice back; the texture keeps its own allocation.
        std::lock_guard init_lock(g_init_mtx);
        VkCommandBuffer ic = init_cmd_locked();
        if (ic == VK_NULL_HANDLE) {
            vkDestroyBuffer(dev, b->zero_buf, nullptr);
            g_vk->free_block(b->mem, kBlock, false, b->base);
            return nullptr;
        }
        vkCmdFillBuffer(ic, b->zero_buf, 0, kBlock, 0);
    }
    b->free[0] = kBlock;
    return b;
}

// MemoryPlacer::place for a texture create_image makes (ctx unused).
bool place(void*, const vk::MemoryPlaceRequest& r, vk::MemoryPlacement& out) {
    if (r.is_buffer || r.mem_type >= 32) return false;
    const VkDeviceSize size = round_up(std::max<VkDeviceSize>(4, r.req.size), 4);
    const VkDeviceSize align = std::max<VkDeviceSize>(4, r.req.alignment);
    // A slab-backed block's base is kHeapSlabAlign aligned: a texture asking for more keeps its own allocation
    // (its bind offset could not be satisfied inside such a block).
    if (align > vk::VkContext::kHeapSlabAlign) return false;
    if (r.requires_dedicated || size > kMaxSize || (g_no_zero_types.load(std::memory_order_relaxed) >> r.mem_type) & 1u) {
        std::lock_guard lk(g_mtx);
        ++(r.requires_dedicated ? g_st.fb_dedicated : size > kMaxSize ? g_st.fb_size : g_st.fb_zero_buf);
        return false;
    }
    {
        std::lock_guard lk(g_mtx);
        if (r.prefers_dedicated) ++g_st.prefers_dedicated;
        if (place_locked(r, size, align, out)) return true;
    }
    std::unique_ptr<Block> nb = make_block(r.mem_type);
    std::lock_guard lk(g_mtx);
    if (!nb) {
        ++g_st.fb_alloc;
        return false;
    }
    ++g_st.blocks;
    ++g_st.blocks_made;
    g_st.block_bytes += kBlock;
    g_blocks.push_back(std::move(nb));
    // Another thread's texture may have taken part of it meanwhile; a fresh block always fits one texture.
    if (place_locked(r, size, align, out)) return true;
    ++g_st.fb_alloc;
    return false;
}

void unplace_locked(const Placed& p) {
    Block& b = *p.block;
    give_range(b, p.off, p.size);
    g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
    if (g_st.live) --g_st.live;
    if (b.bound && --b.bound == 0) b.empty_since = g_present_count.load(std::memory_order_relaxed);
}

// MemoryPlacer::cancel: the image could not be completed after place() (the GPU never saw its range).
void cancel(void*, uint64_t handle) {
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return;
    const Placed p = it->second;
    g_placed.erase(it);
    unplace_locked(p);
}

// Before a released image is destroyed: its placement leaves the table (the handle may be reused right after).
Placed take(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return {};
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return {};
    const Placed p = it->second;
    g_placed.erase(it);
    return p;
}

// After it was destroyed (its GPU work is done): zero the range in the init batch, then hand it out again
// (reap_released_resources; no recording lock needed since 2026-11-30, the init batch has g_init_mtx).
void give_back_zeroed(const Placed& p) CYP_EXCLUDES(g_init_mtx) {
    if (!p.block) return;
    std::lock_guard lk(g_mtx);
    std::lock_guard init_lock(g_init_mtx);
    vkCmdFillBuffer(init_cmd_locked(), p.block->zero_buf, p.off, p.size, 0);
    ++g_st.zeroed;
    g_st.zeroed_bytes += p.size;
    unplace_locked(p);
}

// Frees blocks that stayed empty for kIdlePresents presents, keeping one spare empty block per memory type. Called
// with the "Texture memory" line (presenting thread).
void free_idle_blocks() {
    const uint64_t now = g_present_count.load(std::memory_order_relaxed);
    std::vector<std::unique_ptr<Block>> gone;
    {
        std::lock_guard lk(g_mtx);
        uint32_t spare_kept = 0;  // bit per memory type
        for (auto& b : g_blocks) {
            if (b->bound != 0) continue;
            const uint32_t bit = 1u << std::min<uint32_t>(b->type, 31);
            if (!(spare_kept & bit) || now < b->empty_since + kIdlePresents) {
                spare_kept |= bit;  // the first empty block of a type stays; so do recently emptied ones
                continue;
            }
            gone.push_back(std::move(b));
        }
        std::erase(g_blocks, nullptr);
        g_st.blocks -= std::min<uint64_t>(g_st.blocks, gone.size());
        g_st.block_bytes -= std::min<uint64_t>(g_st.block_bytes, gone.size() * kBlock);
        g_st.blocks_freed += gone.size();
    }
    for (auto& b : gone) {
        vkDestroyBuffer(g_vk->device(), b->zero_buf, nullptr);
        g_vk->free_block(b->mem, kBlock, false, b->base);
    }
}

// "Texture memory (P10)" line, every ~10 s next to "Frame pacing".
void log_stats(double secs) {
    if (!g_vk) return;
    free_idle_blocks();
    Stats s;
    VkDeviceSize free_bytes = 0, largest = 0;
    size_t empty = 0;
    {
        std::lock_guard lk(g_mtx);
        s = g_st;
        for (const auto& b : g_blocks) {
            if (b->bound == 0) ++empty;
            for (const auto& [o, l] : b->free) {
                free_bytes += l;
                largest = std::max(largest, l);
            }
        }
    }
    if (s.placed == 0 && s.fb_size == 0 && s.fb_dedicated == 0 && s.fb_alloc == 0) return;
    static Stats prev;
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    const std::string errors = s.errors ? " | ERRORS " + std::to_string(s.errors) + " (see the first ones above)" : "";
    CYP_LOGI(kTag,
             "Texture memory (P10) %.1fs: pool %s | %llu blocks %.0f MiB (%zu empty), free inside %.1f MiB (largest "
             "%.2f MiB) | placed textures alive %llu holding %.1f MiB | window: placed %llu (%.1f MiB), ranges zeroed "
             "%llu (%.1f MiB), blocks made %llu, freed %llu | own allocation instead (run): %llu over %llu MiB, %llu "
             "dedicated required, %llu block allocation failed, %llu no zeroing buffer (driver prefers dedicated "
             "%llu x)%s",
             secs, g_on.load(std::memory_order_relaxed) ? "on" : "off", static_cast<unsigned long long>(s.blocks),
             mib(s.block_bytes), empty, mib(free_bytes), mib(largest), static_cast<unsigned long long>(s.live),
             mib(s.held_bytes), static_cast<unsigned long long>(s.placed - prev.placed),
             mib(s.placed_bytes - prev.placed_bytes), static_cast<unsigned long long>(s.zeroed - prev.zeroed),
             mib(s.zeroed_bytes - prev.zeroed_bytes), static_cast<unsigned long long>(s.blocks_made - prev.blocks_made),
             static_cast<unsigned long long>(s.blocks_freed - prev.blocks_freed),
             static_cast<unsigned long long>(s.fb_size), static_cast<unsigned long long>(kMaxSize >> 20),
             static_cast<unsigned long long>(s.fb_dedicated), static_cast<unsigned long long>(s.fb_alloc),
             static_cast<unsigned long long>(s.fb_zero_buf), static_cast<unsigned long long>(s.prefers_dedicated),
             errors.c_str());
    prev = s;
}

}  // namespace texmem
