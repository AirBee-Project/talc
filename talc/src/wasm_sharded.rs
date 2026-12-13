//! Multi-threaded WebAssembly allocator that avoids a single global lock.
//!
//! [`TalcLock`](crate::sync::TalcLock) serializes every allocation behind one mutex, so
//! allocation-heavy parallel workloads (e.g. rayon) get slower as threads are added.
//! [`ShardedTalc`] removes that contention in two layers:
//!
//! 1. A per-thread cache of freed small blocks (8..=512 bytes) serves most
//!    allocations and frees without any atomic operation, refilling and flushing
//!    in batches.
//! 2. Everything else goes to one of [`SHARDS`] independent [`Talc`] heaps.
//!    A thread is pinned to a shard on first use, and a table indexed by
//!    wasm page maps any pointer back to the shard that owns it, so a block freed
//!    on another thread returns to the right heap.
//!
//! Requires the `wasm-sharded` feature and `wasm32` with the `atomics` target feature.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use lock_api::{GuardSend, RawMutex};

use crate::base::Talc;
use crate::source::Source;
use crate::sync::TalcLock;
use crate::wasm::WasmBinning;

/// Number of independent heaps. Must be a power of two no larger than 128.
pub const SHARDS: usize = 32;
const PAGE_SIZE: usize = 64 * 1024;
const MAX_WASM_PAGES: usize = 1 << 16;
/// Minimum growth per `memory.grow`, which is a globally synchronizing operation.
const GROW_PAGES: usize = 32;

const MIN_SHIFT: u32 = 3;
const MAX_SHIFT: u32 = 9;
const NUM_BINS: usize = (MAX_SHIFT - MIN_SHIFT + 1) as usize;
const MAX_BIN_CACHED: usize = 64;
const BATCH: usize = 16;

static PAGE_OWNER: [AtomicU8; MAX_WASM_PAGES] = [const { AtomicU8::new(u8::MAX) }; MAX_WASM_PAGES];
static NEXT_SHARD: AtomicU8 = AtomicU8::new(0);

/// Spin lock. `atomic.wait` traps on the browser main thread, so blocking is not an option.
pub struct SpinLock(AtomicBool);

unsafe impl RawMutex for SpinLock {
    #[allow(clippy::declare_interior_mutable_const)]
    const INIT: Self = Self(AtomicBool::new(false));
    type GuardMarker = GuardSend;

    #[inline]
    fn lock(&self) {
        while self.0.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            while self.0.load(Ordering::Relaxed) {
                core::hint::spin_loop();
            }
        }
    }

    #[inline]
    fn try_lock(&self) -> bool {
        self.0.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }

    #[inline]
    unsafe fn unlock(&self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Grows wasm memory for one shard and records which shard owns the new pages.
#[derive(Debug)]
pub struct ShardSource {
    shard: u8,
}

unsafe impl Source for ShardSource {
    fn acquire<B: crate::base::binning::Binning>(
        talc: &mut Talc<Self, B>,
        layout: Layout,
    ) -> Result<(), ()> {
        let mut required =
            crate::base::chunk::required_chunk_size(layout.size()) + crate::base::CHUNK_UNIT;
        if layout.align() > crate::base::CHUNK_UNIT {
            required += layout.align();
        }
        let pages = required.div_ceil(PAGE_SIZE).max(GROW_PAGES);

        let prev = core::arch::wasm32::memory_grow::<0>(pages);
        if prev == usize::MAX {
            return Err(());
        }
        if let Some(owners) = PAGE_OWNER.get(prev..prev + pages) {
            for owner in owners {
                owner.store(talc.source.shard, Ordering::Relaxed);
            }
        }
        // Stop one chunk short of the 4 GiB boundary so pointer arithmetic cannot wrap.
        let base = prev * PAGE_SIZE;
        let mut size = pages * PAGE_SIZE;
        if base.wrapping_add(size) == 0 {
            size -= crate::base::CHUNK_UNIT;
        }
        match unsafe { talc.claim(base as *mut u8, size) } {
            Some(_) => Ok(()),
            None => Err(()),
        }
    }
}

type Heap = TalcLock<SpinLock, ShardSource, WasmBinning>;

#[repr(align(64))]
struct Shard(Heap);

const fn make_shards() -> [Shard; SHARDS] {
    let mut shards = [const { core::mem::MaybeUninit::<Shard>::uninit() }; SHARDS];
    let mut i = 0;
    while i < SHARDS {
        shards[i] =
            core::mem::MaybeUninit::new(Shard(TalcLock::new(ShardSource { shard: i as u8 })));
        i += 1;
    }
    // SAFETY: every element was initialized above.
    unsafe {
        core::mem::transmute::<[core::mem::MaybeUninit<Shard>; SHARDS], [Shard; SHARDS]>(shards)
    }
}

static HEAPS: [Shard; SHARDS] = make_shards();

#[repr(C)]
struct FreeNode {
    next: *mut FreeNode,
}

#[derive(Clone, Copy)]
struct Bin {
    head: *mut FreeNode,
    len: usize,
}

impl Bin {
    const fn new() -> Self {
        Self { head: ptr::null_mut(), len: 0 }
    }

    #[inline]
    unsafe fn push(&mut self, p: *mut u8) {
        let node = p.cast::<FreeNode>();
        unsafe { (*node).next = self.head };
        self.head = node;
        self.len += 1;
    }

    #[inline]
    unsafe fn pop(&mut self) -> *mut u8 {
        let node = self.head;
        if node.is_null() {
            return ptr::null_mut();
        }
        self.head = unsafe { (*node).next };
        self.len -= 1;
        node.cast()
    }
}

const TLS_READY: u64 = 0x5441_4C43_5348_5244;

struct ThreadState {
    magic: u64,
    shard: u8,
    bins: [Bin; NUM_BINS],
}

impl ThreadState {
    #[inline]
    fn shard(&mut self) -> usize {
        if (self.shard as usize) < SHARDS {
            return self.shard as usize;
        }
        let s = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) & (SHARDS as u8 - 1);
        self.shard = s;
        s as usize
    }
}

// No `Drop` on the state keeps this a plain `#[thread_local]` and avoids re-entering the
// allocator during thread teardown.
std::thread_local! {
    static STATE: UnsafeCell<ThreadState> = const {
        UnsafeCell::new(ThreadState {
            magic: TLS_READY,
            shard: u8::MAX,
            bins: [Bin::new(); NUM_BINS],
        })
    };
}

#[inline]
fn with_state<R>(f: impl FnOnce(&mut ThreadState) -> R) -> Option<R> {
    STATE
        .try_with(|cell| {
            // Worker startup allocates its TLS block via `__wbindgen_malloc` before
            // `__wasm_init_tls` runs (`__tls_base == 0`). When `STATE` is at TLS
            // offset 0, `try_with` returns `Err`; at a non-zero offset, checking
            // `magic` through the raw pointer avoids creating `&mut` or writing to
            // shared low linear memory.
            let ptr = cell.get();
            if unsafe { (*ptr).magic } != TLS_READY {
                return None;
            }
            Some(f(unsafe { &mut *ptr }))
        })
        .ok()
        .flatten()
}

#[inline]
fn bin_of(layout: Layout) -> Option<usize> {
    if layout.align() > 8 || layout.size() > (1 << MAX_SHIFT) {
        return None;
    }
    let rounded = layout.size().max(1 << MIN_SHIFT).next_power_of_two();
    Some((rounded.trailing_zeros() - MIN_SHIFT) as usize)
}

#[inline]
fn slot_layout(bin: usize) -> Layout {
    // SAFETY: the size is a power of two between 8 and 512 and the alignment is 8.
    unsafe { Layout::from_size_align_unchecked(1 << (bin as u32 + MIN_SHIFT), 8) }
}

#[inline]
fn owner_of(p: *mut u8) -> usize {
    PAGE_OWNER[(p as usize) >> 16].load(Ordering::Relaxed) as usize
}

/// A [`GlobalAlloc`] for multi-threaded WebAssembly: per-thread caches over sharded [`Talc`] heaps.
///
/// # Example
/// ```ignore
/// #[global_allocator]
/// static ALLOC: talc::wasm_sharded::ShardedTalc = talc::wasm_sharded::ShardedTalc::new();
/// ```
pub struct ShardedTalc;

impl ShardedTalc {
    /// Creates the allocator. All state lives in statics, so every instance shares it.
    pub const fn new() -> Self {
        Self
    }
}

impl Default for ShardedTalc {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl GlobalAlloc for ShardedTalc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return layout.align() as *mut u8;
        }
        let Some(bin) = bin_of(layout) else {
            let shard = with_state(|s| s.shard()).unwrap_or(0);
            return unsafe { HEAPS[shard].0.alloc(layout) };
        };
        let slot = slot_layout(bin);
        with_state(|state| {
            let shard = state.shard();
            let cached = unsafe { state.bins[bin].pop() };
            if !cached.is_null() {
                return cached;
            }
            let mut talc = HEAPS[shard].0.lock();
            let first = unsafe { talc.allocate(slot) }.map_or(ptr::null_mut(), NonNull::as_ptr);
            if first.is_null() {
                return first;
            }
            for _ in 1..BATCH {
                match unsafe { talc.allocate(slot) } {
                    Some(p) => unsafe { state.bins[bin].push(p.as_ptr()) },
                    None => break,
                }
            }
            first
        })
        .unwrap_or_else(|| unsafe { HEAPS[0].0.alloc(slot) })
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { self.alloc(layout) };
        if !p.is_null() && layout.size() != 0 {
            unsafe { ptr::write_bytes(p, 0, layout.size()) };
        }
        p
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        if layout.size() == 0 || p.is_null() {
            return;
        }
        let owner = owner_of(p);
        let Some(heap) = HEAPS.get(owner) else { return };
        let Some(bin) = bin_of(layout) else {
            return unsafe { heap.0.dealloc(p, layout) };
        };
        let slot = slot_layout(bin);
        let cached = with_state(|state| {
            // A block from another shard must not enter this thread's cache: a later
            // flush would hand it to the wrong heap.
            if state.shard() != owner {
                return false;
            }
            unsafe { state.bins[bin].push(p) };
            if state.bins[bin].len >= MAX_BIN_CACHED {
                let mut talc = heap.0.lock();
                for _ in 0..BATCH {
                    let q = unsafe { state.bins[bin].pop() };
                    if q.is_null() {
                        break;
                    }
                    unsafe { talc.deallocate(q, slot) };
                }
            }
            true
        })
        .unwrap_or(false);
        if !cached {
            unsafe { heap.0.lock().deallocate(p, slot) };
        }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size == 0 {
            unsafe { self.dealloc(p, layout) };
            return layout.align() as *mut u8;
        }
        let new_layout = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
        if layout.size() == 0 {
            return unsafe { self.alloc(new_layout) };
        }
        match (bin_of(layout), bin_of(new_layout)) {
            (Some(a), Some(b)) if a == b => p,
            (None, None) => match HEAPS.get(owner_of(p)) {
                Some(heap) => unsafe { heap.0.realloc(p, layout, new_size) },
                None => ptr::null_mut(),
            },
            _ => {
                let new = unsafe { self.alloc(new_layout) };
                if !new.is_null() {
                    unsafe {
                        ptr::copy_nonoverlapping(p, new, layout.size().min(new_size));
                        self.dealloc(p, layout);
                    }
                }
                new
            }
        }
    }
}
